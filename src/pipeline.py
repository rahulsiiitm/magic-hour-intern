"""End-to-end subtitle pipeline with optional content-aware enhancements."""

from __future__ import annotations

import os
import tempfile
import time
import warnings
from dataclasses import asdict, replace
from pathlib import Path
from typing import Callable

import numpy as np

from src._3_creative.planning.caption_analysis import analyze_captions
from src._3_creative.semantics.creative_profile import CreativeProfiler, assign_semantic_roles, sample_visual_intent
from src._3_creative.semantics import resolve_phrase_prominence
from src._3_creative.palette.palette_registry import apply_profile_palette, resolve_profile_palette
from src._3_creative.style.visual_style_plan import resolve_visual_style_plan, apply_visual_style_plan_to_style
from src._4_layout.contrast_adapter import ContrastSafetyAdapter, CaptionGeometryContext
from src._3_creative.style.style_library import select_creative_style, resolve_creative_style, FONT_PAIRINGS, PlacementGeometryEnvelope
from src._4_layout.caption_composition import CaptionCompositionPolicy, apply_composition_effects
from src._2_speech.caption_chunker import (
    chunk_words,
    fit_captions_to_line_limit,
    merge_micro_captions,
    refine_phrase_boundaries,
)
from src._3_creative.placement.podcast_placement import (
    PodcastPlacementPlanner,
    PodcastStabilityConfig,
)
from src._4_layout.temporal import trim_post_speech_tails_at_cuts
from src._5_render import compose
from src._1_understanding.content_classification import (
    GenreFusion,
)
from src._1_understanding.content_profile import (
    ContentFormat,
    ContentStyleProfiler,
    format_to_content_category,
    resolve_layout_category,
    resolve_podcast_category,
)
from src._0_media import extract_audio, get_video_info
from src._3_creative.typography.font_profiles import font_profile_metadata
from src._2_speech.alignment import align_words
from src._2_speech.canonical_speech import (
    CanonicalSpeechPlan,
    build_canonical_speech_plan,
)
from src._3_creative.creative_context import (
    CREATIVE_CONTEXT_SCHEMA_VERSION,
    CreativeContext,
)
from src._4_layout.layout import (
    LayoutEngine,
    is_portrait,
    resolve_caption_style,
    resolve_visual_config,
)
from src.core.models import (
    CaptionPlan,
    FrameAnalysis,
    OcclusionDecision,
    PipelineConfig,
    PipelineDiagnostics,
    PlacementPlan,
    VideoInfo,
)
from src._3_creative.placement.occlusion_policy import OcclusionPlanner
from src._3_creative.placement.placement import (
    PlacementPlanner,
    PlacementPreference,
    plan_normal_mode_placements,
    resolve_placement_preference,
)
from src._1_understanding.occupancy import (
    EMPTY_TRACK,
    OccupancyClass,
    OccupancyTrack,
)
from src._1_understanding.analysis_bundle import AnalysisBundle, build_analysis_bundle
from src.core.pipeline_support import (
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
    _enforce_bottom_safe_margin,
    _print_per_plan_diagnostics,
)
from src._3_creative.style.style_resolver import renderer_mode_identifier, resolve_pipeline_style
from src._3_creative.style.template_registry import resolve_production_template
from src._3_creative.style.style_profiles import (
    ContentCategory,
    resolve_style_profile,
    PlacementPolicyType,
    PodcastFormat,
    SubtitleMode,
    resolve_caption_behavior_policy,
    resolve_podcast_format,
)
from src._3_creative.style.caption_style_presets import (
    apply_caption_style_preset,
    caption_style_preset_metadata,
    CaptionStylePresetName,
    resolve_caption_style_preset,
)
from src._3_creative.style.styles import (
    apply_caption_behavior_defaults,
    apply_caption_behavior_to_plans,
    apply_caption_behavior_to_style,
    apply_style_profile,
)
from src._1_understanding.semantic_genre import build_transcript_classifier
from src._2_speech.prominence import analyze_word_prominence
from src._1_understanding.visual_genre import classify_video_visual
from src._2_speech.transcription import transcribe
from src._1_understanding.analysis_cache import MANIFEST_SCHEMA_VERSION
from src._1_understanding.vision import VisionAnalyzer, smart_placement_dependencies_available


ProgressCallback = Callable[[str, int, int], None]
DiagnosticsCallback = Callable[[PipelineDiagnostics], None]


def _keyframe_motion_padding(template, style):
    """Placement reservation for a keyframe-motion template (None otherwise)."""
    if not template.keyframe_motion:
        return None
    from src._3_creative.motion.keyframe_motion import motion_extent, resolve_motion_preset
    extent = motion_extent(resolve_motion_preset(template.keyframe_motion))
    # Offsets are in em of the largest word the layout can draw.
    em_px = style.font_size * max(1.0, style.editorial_scale, style.normal_scale)
    return lambda width, height: extent.padding(width, height, em_px)


def _portrait_travel_rooms(placement_plans, video_info, platform):
    """(left, right) px each placed block may travel inside the portrait safe area."""
    if not placement_plans or video_info.height <= video_info.width:
        return ()
    from src._3_creative.style.presets import resolve_platform_safe_area
    area = resolve_platform_safe_area(platform, video_info.width, video_info.height)
    left, right = video_info.width * area.left, video_info.width * (1 - area.right)
    return [(max(0, int(p.placement.x - left)),
             max(0, int(right - (p.placement.x + p.placement.width))))
            for p in placement_plans]


def run_pipeline(
    config: PipelineConfig,
    *,
    video_info: VideoInfo | None = None,
    progress_callback: ProgressCallback | None = None,
    diagnostics_callback: DiagnosticsCallback | None = None,
) -> Path:
    """Run the configured pipeline and return the final captioned MP4 path."""
    # Canonical replay is detected before models, ASR, or alignment are touched.
    # Legacy contextual-plan files retain their existing compatibility route.
    if config.creative_plan:
        import json
        from src._3_creative.creative_plan import CREATIVE_PLAN_SCHEMA_VERSION
        artifact = json.loads(Path(config.creative_plan).read_text(encoding="utf-8"))
        if artifact.get("schema_version") == CREATIVE_PLAN_SCHEMA_VERSION:
            from src._3_creative.creative_plan_replay import render_from_creative_plan
            return render_from_creative_plan(config.creative_plan, config.input_video,
                                            config.output_video, video_info=video_info,
                                            progress_callback=progress_callback)
    pipeline_started = time.perf_counter()
    try:
        import torch
        if torch.cuda.is_available():
            _ = torch.nn.functional.conv2d(
                torch.zeros(1, 1, 3, 3, device="cuda"),
                torch.zeros(1, 1, 1, 1, device="cuda")
            )
    except Exception:
        pass
    smart_placement_explicit = (
        config.smart_placement or config.smart_placement_is_manual
    )
    config, style_behavior = resolve_pipeline_style(config)
    spatiotemporal_requested = (
        config.placement_engine == "spatiotemporal"
        and config.subtitle_mode is not SubtitleMode.NORMAL
    )
    if spatiotemporal_requested:
        if config.ai_creative or config.creative_plan:
            raise ValueError("Spatiotemporal placement cannot combine with a separate placement-replacing creative route")
        if config.layout_position_is_manual:
            raise ValueError("Spatiotemporal placement requires automatic placement; remove the manual position override")
        config = replace(config, dynamic_captions=True, smart_placement=True, smart_placement_is_manual=True)
        smart_placement_explicit = True
    if config.ai_vision and not (config.ai_creative or config.ai_palette):
        raise ValueError("AI vision requires ai_creative or ai_palette.")
    if config.ai_review and not config.ai_creative:
        raise ValueError("AI review requires ai_creative; use --ai-creative.")
    if config.ai_creative or config.creative_plan or config.ai_palette or config.caption_accent_color:
        if not style_behavior.is_dynamic:
            raise ValueError("Contextual creative planning requires V3.")
        config = replace(config, dynamic_captions=True)
    # Global production rule, including explicit legacy/manual upper positions.
    upper_requested = config.layout.position.lower().startswith(("top", "upper"))
    if upper_requested:
        config = replace(config,layout=replace(config.layout,position="bottom-center-safe"))
    creative_plan = None
    template_selection = (
        resolve_production_template(explicit_template=config.caption_style_preset)
        if config.caption_style_preset is not None else None
    )
    requested_template_layout = config.layout
    explicit_caption_style_preset = template_selection.template.preset if template_selection else None
    if explicit_caption_style_preset is not None and not style_behavior.is_dynamic:
        raise ValueError("Caption style presets currently require the V3 renderer.")
    caption_style_preset = explicit_caption_style_preset
    caption_style_preset_source = template_selection.source if template_selection else "none"
    composition_policy = None
    if config.layout_position_is_manual:
        config = replace(config, smart_placement=False)
    profile = None
    typography_selection = None
    behavior_policy = None
    placement_preference = None
    content_category_source = "none"
    content_format_source = "none"
    effective_format = None
    behavior_policy_source = "none"
    placement_source = "fallback"
    smart_placement_auto_enabled = False
    placement_fallback_reason = ""
    content_classification = None
    content_style_profile = None
    semantic_category = None
    layout_category = None
    transcript_prediction = None
    visual_prediction = None
    creative_diagnostics = {"active":False,"prosody_active":False,
                            "prosody_status":"inactive: audio adapter remains evaluation-only"}
    placement_route = {
        "requested_engine": config.placement_engine,
        "effective_engine": "normal" if config.subtitle_mode is SubtitleMode.NORMAL else "legacy",
        "fallback_reason": None,
    }
    creative_diagnostics["placement_route"] = placement_route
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
    speech_plan: CanonicalSpeechPlan | None = None
    with tempfile.TemporaryDirectory(prefix="src_") as tmp:
        if speech_timing:
            # PyAV decodes the original audio directly. Re-encoding to MP3
            # changes acoustic boundaries and can move ASR words into pauses.
            audio_path = input_path
        else:
            audio_path = Path(tmp) / "audio.mp3"
            _notify(progress_callback, "Extracting audio", 0, 1)
            extract_audio(input_path, audio_path)
            _notify(progress_callback, "Extracting audio", 1, 1)

        speech_stage_labels = {
            "transcription": "Transcribing with faster-whisper",
            "script_alignment": "Aligning to transcript",
            "acoustic_alignment": "Aligning words to audio",
        }

        def speech_stage(stage: str, done: bool) -> None:
            _notify(progress_callback, speech_stage_labels[stage], int(done), 1)

        speech_plan = build_canonical_speech_plan(
            audio_path,
            input_path,
            language=config.language,
            prompt=config.whisper_prompt,
            model_size=config.whisper_model,
            device=config.whisper_device,
            compute_type=config.whisper_compute_type,
            cpu_model_size=config.cpu_model,
            speech_timing=speech_timing,
            transcript_path=config.transcript_path,
            transcribe_fn=transcribe,
            align_words_fn=align_words,
            stage_callback=speech_stage,
            transcription_callback=(
                lambda raw_words: _print_word_stage("TRANSCRIBED", list(raw_words))
                if config.caption_diagnostics
                else None
            ),
        )
        words = speech_plan.to_legacy_words()
        creative_diagnostics["speech"] = asdict(speech_plan.provenance)
        print(f"ASR: {speech_plan.provenance.primary_model} "
              f"{speech_plan.provenance.primary_device}/{speech_plan.provenance.primary_compute_type}; "
              f"effective={speech_plan.provenance.effective_model} "
              f"{speech_plan.provenance.effective_device}/{speech_plan.provenance.effective_compute_type}; "
              f"recovery_windows={speech_plan.provenance.recovery_windows}")

    if getattr(config, "content_format", None) is not None:
        effective_format = ContentFormat(config.content_format)
        content_format_source = "manual"

    effective_category = config.content_category
    if effective_category is not None:
        content_category_source = "manual"
    elif effective_format is not None:
        effective_category = format_to_content_category(effective_format)
        content_category_source = "manual_format"

    if effective_category is None and config.auto_classify_content:
        _notify(progress_callback, "Classifying content profile", 0, 1)
        transcript_prediction = build_transcript_classifier(
            config.content_classifier_mode,
        ).classify(words)
        visual_prediction = classify_video_visual(input_path, video_info.duration)
        content_classification = GenreFusion().fuse(
            transcript_prediction,
            visual_prediction,
        )
        effective_category = content_classification.category
        content_category_source = "automatic"
        _notify(progress_callback, "Classifying content profile", 1, 1)

    creative_profile = None
    if effective_format is not None or config.auto_classify_content or config.ai_creative:
        density, character = sample_visual_intent(input_path, video_info.duration)
        creative_profile = CreativeProfiler().profile(
            words, effective_category,
            category_confidence=(
                content_classification.confidence
                if content_classification is not None else 1.0
            ),
            visual_density=density,
            visual_character=character,
        )
        content_style_profile = ContentStyleProfiler().profile(
            words,
            creative_profile,
            classification=content_classification,
            manual_format=effective_format,
            language=config.language,
        )
        creative_diagnostics["content_style_profile"] = asdict(content_style_profile)

    semantic_category = (
        content_style_profile.category
        if content_style_profile is not None
        else effective_category
    )
    layout_category = (
        resolve_layout_category(content_style_profile)
        if content_style_profile is not None
        else effective_category
    )
    podcast_category = (
        resolve_podcast_category(content_style_profile)
        if content_style_profile is not None
        else effective_category
    )
    creative_diagnostics.update({
        "semantic_category": getattr(semantic_category, "value", None),
        "layout_category": getattr(layout_category, "value", None),
    })

    podcast_format, podcast_format_source = resolve_podcast_format(
        podcast_category,
        video_info.duration,
        manual_override=config.podcast_format,
    )

    if layout_category is not None or config.caption_behavior_override is not None:
        behavior_policy = resolve_caption_behavior_policy(
            layout_category or ContentCategory.OTHER,
            manual_override=config.caption_behavior_override,
        )
        behavior_policy_source = (
            "manual" if config.caption_behavior_override is not None else "category"
        )
    if semantic_category is not None:
        profile = resolve_style_profile(semantic_category)
        if profile.placement_policy is not PlacementPolicyType.BOTTOM_CENTER_SAFE:
            raise ValueError(f"Placement policy not implemented: {profile.placement_policy.value}")
        if style_behavior.is_dynamic and profile.composition_policy is not None:
            composition_policy = CaptionCompositionPolicy(
                composition=profile.composition_policy,
            )
    if template_selection is not None:
        caption_style_preset = template_selection.template.preset
        composition_policy = template_selection.template.composition
        creative_diagnostics["template_selection"] = asdict(template_selection)
        creative_diagnostics["template_authority"] = {
            "styling": "resolved-template",
            "adaptations": "geometry-and-local-contrast-safety-only",
            "suppressed": [name for name, enabled in (
                ("creative_style", config.creative_style),
                ("contextual_planning", config.ai_creative or config.creative_plan),
                ("subject_palette", config.ai_palette or config.caption_accent_color),
            ) if enabled],
        }
    if behavior_policy is not None:
        placement_preference = resolve_placement_preference(
            behavior_policy,
            base_hysteresis=config.vision.hysteresis,
        )
        position = (
            config.layout.position
            if config.layout_position_is_manual
            else behavior_policy.fallback_placement.value
        )
        if position in ("top", "upper"):
            position = PlacementPolicyType.BOTTOM_CENTER_SAFE.value
        max_lines = (
            config.layout.max_lines
            if config.layout_max_lines_is_manual
            else min(config.layout.max_lines, behavior_policy.max_lines)
        )
        smart_placement = config.smart_placement
        if config.layout_position_is_manual:
            # Explicit fixed geometry is more specific than smart placement.
            smart_placement = False
            placement_source = "manual"
        elif smart_placement_explicit:
            placement_source = (
                "existing-smart-placement"
                if smart_placement
                else "category-policy"
            )
        elif placement_preference.auto_smart_placement:
            if smart_placement_dependencies_available():
                smart_placement = True
                smart_placement_auto_enabled = True
                placement_source = "existing-smart-placement"
            else:
                smart_placement = False
                placement_source = "fallback"
                placement_fallback_reason = "smart-placement dependencies unavailable"
        else:
            placement_source = "category-policy"
        config = replace(
            config,
            style=(config.style if template_selection is not None else
                   apply_caption_behavior_defaults(config.style, behavior_policy)),
            layout=replace(config.layout, position=position, max_lines=max_lines),
            smart_placement=smart_placement,
        )
    elif config.layout_position_is_manual:
        placement_source = "manual"
        if config.layout.position in ("top", "upper"):
            config = replace(
                config,
                layout=replace(config.layout, position=PlacementPolicyType.BOTTOM_CENTER_SAFE.value),
            )
    elif config.smart_placement:
        placement_source = "existing-smart-placement"

    if template_selection is not None and template_selection.template.max_lines is not None:
        config = replace(config, layout=replace(config.layout,
            max_lines=min(requested_template_layout.max_lines, template_selection.template.max_lines),
            position=(config.layout.position if config.layout_position_is_manual
                      or template_selection.template.default_placement is None
                      else template_selection.template.default_placement.value)),
            smart_placement=(config.smart_placement if smart_placement_explicit else
                bool(not config.layout_position_is_manual and template_selection.template.preferred_regions
                     and smart_placement_dependencies_available())))
        if template_selection.template.preferred_regions:
            from src._3_creative.style.style_profiles import CaptionStability
            placement_preference = PlacementPreference(
                template_selection.template.preferred_regions, CaptionStability.HIGH,
                True, config.vision.hysteresis, template_selection.template.default_placement)
        if not config.layout_position_is_manual and not config.smart_placement:
            placement_source = "template-default"

    resolved_style, resolved_layout = resolve_visual_config(
        video_info,
        config.style,
        config.layout,
    )

    # ------------------------------------------------------------------
    # NORMAL mode guard.
    # When subtitle_mode is NORMAL, bypass all creative/category routing
    # and force a fixed, conventional rendering treatment.
    # This block must come before apply_style_profile / apply_caption_style_preset
    # so that creative selections cannot bleed through.
    # ------------------------------------------------------------------
    is_normal_mode = config.subtitle_mode is SubtitleMode.NORMAL
    if is_normal_mode:
        template_selection = resolve_production_template(explicit_template="normal-subtitle")
        creative_diagnostics["template_selection"] = asdict(template_selection)
        normal_preset = resolve_caption_style_preset(
            CaptionStylePresetName.NORMAL_SUBTITLE.value
        )
        caption_style_preset = normal_preset
        caption_style_preset_source = "normal-mode"
        # Force stable bottom-center-safe; disable all dynamic placement.
        config = replace(
            config,
            smart_placement=False,
            layout=replace(config.layout, position="bottom-center-safe"),
        )
        resolved_layout = replace(resolved_layout, position="bottom-center-safe")
        # Suppress creative font-role promotion (editorial_word_limit=0).
        resolved_style = replace(resolved_style, editorial_word_limit=0)
        # Reset profile/behavior so category routing is fully bypassed.
        profile = None
        behavior_policy = None
        placement_preference = None
        composition_policy = None
        placement_source = "normal-mode"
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

    if caption_style_preset is None:
        resolved_style = apply_style_profile(resolved_style, profile)
    resolved_style = apply_caption_behavior_to_style(
        resolved_style,
        behavior_policy if template_selection is None else None,
        editorial_limit_is_manual=(config.style.editorial_word_limit != 1),
    )
    if caption_style_preset is not None:
        resolved_style = apply_caption_style_preset(
            resolved_style,
            caption_style_preset,
        )
        if template_selection is not None:
            from src._3_creative.style.template_adaptation import apply_template_execution_settings
            resolved_style, resolved_layout = apply_template_execution_settings(
                resolved_style, resolved_layout, template_selection.template, video_info,
                platform=config.platform)
            if config.pastor_stroke:
                from src._3_creative.style.stressed_headline_treatments import apply_headline_stroke
                resolved_style = apply_headline_stroke(resolved_style, template_selection.template)
        if is_normal_mode:
            resolved_style = replace(resolved_style, editorial_word_limit=0)
        if (
            template_selection is None
            and caption_style_preset_source in ("automatic", "manual_profile")
            and content_style_profile is not None
        ):
            palette_selection = resolve_profile_palette(content_style_profile)
            resolved_style = apply_profile_palette(resolved_style, palette_selection)
            creative_diagnostics["palette_selection"] = asdict(palette_selection)
        typography_selection = {
            "content_category": (
                semantic_category.value if semantic_category is not None else None
            ),
            **caption_style_preset_metadata(
                caption_style_preset,
                resolved_style,
            ),
        }
    elif profile is not None:
        typography_selection = {
            "content_category": (
                semantic_category or ContentCategory.OTHER
            ).value,
            "style_family": profile.style_family.value,
            **font_profile_metadata(profile.font_category),
            "font_size": resolved_style.font_size,
            "hero_scale": resolved_style.editorial_scale,
        }
    if composition_policy is not None and style_behavior.is_dynamic:
        resolved_style = apply_composition_effects(resolved_style, composition_policy)

    visual_style_updated = False
    visual_style_plan = None
    if (
        config.dynamic_captions
        or style_behavior.is_dynamic
        or style_behavior.is_editorial
        or style_behavior.is_polished
        or config.ai_creative
        or bool(config.creative_plan)
        or caption_style_preset is not None
        or content_style_profile is not None
    ):
        visual_style_plan = resolve_visual_style_plan(
            video_info,
            resolved_style,
            content_style_profile=content_style_profile,
            caption_style_preset=caption_style_preset,
            preset_source=("template" if template_selection is not None and not is_normal_mode
                          else caption_style_preset_source),
            category=getattr(semantic_category, "value", None),
            visual_intelligence=template_selection is None,
        )
        resolved_style = apply_visual_style_plan_to_style(resolved_style, visual_style_plan)
        creative_diagnostics["visual_style_plan"] = asdict(visual_style_plan)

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
        if behavior_policy is not None:
            placement_mode = "smart" if config.smart_placement else resolved_layout.position
            print(
                "CAPTION BEHAVIOR: "
                f"category={(layout_category or ContentCategory.OTHER).value}, "
                f"category_source={content_category_source}, "
                f"podcast_format={podcast_format.value if podcast_format else 'n/a'}, "
                f"podcast_format_source={podcast_format_source}, "
                f"policy_source={behavior_policy_source}, "
                f"placement={placement_mode}, "
                f"motion={behavior_policy.motion_intensity.value}, "
                f"emphasis={behavior_policy.keyword_emphasis.value}, "
                f"editorial={behavior_policy.editorial_allowance.value}"
            )
        if typography_selection is not None:
            print(
                "TYPOGRAPHY: "
                f"category={typography_selection['content_category']}, "
                f"family={typography_selection['style_family']}, "
                f"preset={typography_selection.get('caption_style_preset') or 'none'}, "
                f"profile={typography_selection['font_profile']}, "
                f"normal_category={typography_selection['normal_font_category']}, "
                f"normal_font={typography_selection['normal_font_file']}, "
                f"normal_weight={typography_selection['normal_weight']}, "
                f"hero_category={typography_selection['hero_font_category']}, "
                f"hero_font={typography_selection['hero_font_file']}, "
                f"hero_weight={typography_selection['hero_weight']}, "
                f"font_size={typography_selection['font_size']}, "
                f"hero_scale={typography_selection['hero_scale']:.3f}, "
                f"fallback_used={str(typography_selection['fallback_used']).lower()}"
            )

    engine_kwargs = (
        {"composition_policy": composition_policy}
        if composition_policy is not None else {}
    )
    engine = LayoutEngine(
        video_info,
        resolved_style,
        resolved_layout,
        **engine_kwargs,
    )
    _notify(progress_callback, "Calculating layout", 0, 1)
    analyses: list[FrameAnalysis] = []
    analysis_bundle: AnalysisBundle | None = None
    captions = []
    plans: list[CaptionPlan] = []
    placement_plans: list[PlacementPlan] = []
    occlusion_decisions: list[OcclusionDecision] = []
    serif_compositor: dict[str, Any] = {}
    occupancy_track: OccupancyTrack = EMPTY_TRACK
    occupancy_error: str | None = None
    occupancy_failures: tuple[tuple[str, str], ...] = ()
    vision_analysis_seconds = 0.0
    occupancy_detection_seconds = 0.0
    vision_cache_hit = False
    analysis_cache_diagnostics = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "key": "",
        "hit": False,
        "path": "",
        "load_seconds": 0.0,
        "write_seconds": 0.0,
        "invalidation_reason": "not_run",
        "frame_count": 0,
    }
    visual_evidence_required = bool(
        config.smart_placement
        or config.behind_subject
        or is_normal_mode
        or (
            style_behavior.is_dynamic
            and not (style_behavior.is_editorial or style_behavior.is_polished)
        )
    )

    analysis_attempted = False

    def _ensure_analysis_bundle() -> tuple[AnalysisBundle | None, list[FrameAnalysis]]:
        nonlocal analysis_bundle, analyses, occupancy_track
        nonlocal occupancy_error, occupancy_failures
        nonlocal vision_analysis_seconds, occupancy_detection_seconds
        nonlocal analysis_cache_diagnostics, vision_cache_hit, analysis_attempted
        if analysis_attempted or analysis_bundle is not None:
            return analysis_bundle, analyses
        if not visual_evidence_required:
            return None, []
        analysis_attempted = True
        _notify(progress_callback, "Analyzing video frames", 0, 1)
        try:
            _release_gpu_cache()
            analysis_config = config.vision
            if template_selection is not None and (template_selection.template.kinetic_grammar
                    or config.sara_placement_policy == "face-side"):
                # Redline protects detector faces, not the shared upper-head
                # expansion. Placement adds its own small face clearance.
                analysis_config = replace(config.vision, face_margin_x=0., face_margin_y=0.)
            analyzer = VisionAnalyzer(analysis_config)
            analysis_result = build_analysis_bundle(
                input_path,
                video_info,
                analysis_config,
                analyzer=analyzer,
            )
            analysis_bundle = analysis_result.bundle
            analyses = list(analysis_bundle.frame_analysis)
            occupancy_track = analysis_bundle.occupancy_track
            occupancy_error = analysis_result.occupancy_error
            occupancy_failures = analysis_result.occupancy_failures
            vision_analysis_seconds = analysis_result.vision_analysis_seconds
            occupancy_detection_seconds = analysis_result.occupancy_detection_seconds
            analysis_cache_diagnostics = dict(analysis_result.cache_diagnostics)
            vision_cache_hit = analysis_cache_diagnostics.get("hit") is True
            _notify(progress_callback, "Analyzing video frames", 1, 1)
            return analysis_bundle, analyses
        except Exception as exc:
            print(f"\nSmart placement unavailable; using fixed caption position: {exc}")
            analyses = []
            analysis_bundle = None
            occupancy_track = EMPTY_TRACK
            occupancy_error = f"{type(exc).__name__}: {exc}"
            return None, []

    creative_context: CreativeContext | None = None

    def make_creative_context() -> CreativeContext | None:
        return (
            CreativeContext(
                schema_version=CREATIVE_CONTEXT_SCHEMA_VERSION,
                video_info=video_info,
                speech=speech_plan,
                analysis=analysis_bundle,
                classification=content_classification,
                content_profile=content_style_profile,
            )
            if not is_normal_mode and speech_plan is not None
            else None
        )

    if config.dynamic_captions or config.smart_placement or config.behind_subject or is_normal_mode:
        chunk_engine = engine
        if template_selection is not None and template_selection.template.handwritten_grammar:
            # Typography redesign must not retokenize/resegment existing speech.
            # Preserve this template's established chunk measurement contract;
            # final treatment measurement uses the new resolved roles below.
            chunk_preset = replace(template_selection.template.preset,
                primary_font="library_kalam_kalam_regular", hero_font="anton_regular")
            chunk_style = apply_caption_style_preset(replace(resolved_style,numeric_font_path=""),chunk_preset)
            chunk_engine = LayoutEngine(video_info,chunk_style,resolved_layout,
                composition_policy=replace(composition_policy,hero_uppercase=True))
        if template_selection is not None and template_selection.template.clause_char_limits:
            # Reference segmentation: clause punctuation, then a character budget.
            from src._2_speech.caption_chunker import chunk_clause_char_blocks
            min_chars, max_chars = template_selection.template.clause_char_limits
            captions = chunk_clause_char_blocks(
                words, min_chars=min_chars, max_chars=max_chars,
                sentence_only=template_selection.template.sentence_boundaries_only)
            if template_selection.template.max_block_words:
                from src._2_speech.caption_chunker import split_long_captions
                captions = split_long_captions(
                    captions, max_words=template_selection.template.max_block_words)
                from src._2_speech.caption_chunker import _merge_flashing_clause_blocks
                captions = _merge_flashing_clause_blocks(captions, max_chars)
        elif style_behavior.progressive_reveal and config.phrase_aware_chunking:
            # PHRASE_AWARE_CHUNKING_V2: global DP optimisation.
            from src._2_speech.caption_chunker_v2 import phrase_chunk_words
            line_count = lambda caption: chunk_engine.dynamic_line_count(
                analyze_captions([caption], **analysis_options)[0]
            )
            captions = phrase_chunk_words(
                words,
                portrait=portrait,
                measure_width=chunk_engine.measure_words_width,
                safe_width=float(chunk_engine.area_width),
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
                captions = refine_phrase_boundaries(
                    captions, portrait=portrait,
                    extra_weak_end=(template_selection.template.weak_boundary_words
                                    if template_selection is not None else ()))
            if portrait or style_behavior.phrase_polish:
                line_count = lambda caption: chunk_engine.dynamic_line_count(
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
                block_words = (template_selection.template.max_block_words
                               if template_selection is not None else None)
                if block_words:
                    # Short, punchy blocks split at their most natural break.
                    from src._2_speech.caption_chunker import split_long_captions
                    captions = split_long_captions(captions, max_words=block_words)
                if template_selection is not None and template_selection.template.release_hanging_words:
                    from src._2_speech.caption_chunker import release_hanging_words
                    captions = release_hanging_words(
                        captions, line_count=line_count,
                        max_lines=resolved_layout.max_lines,
                        max_words=(block_words + 1) if block_words else 6)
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
        plans = apply_caption_behavior_to_plans(
            plans, behavior_policy if template_selection is None else None)
        _validate_plan_coverage(words, plans)
        word_prominence = ()
        if style_behavior.is_dynamic:
            if creative_profile is None:
                _ensure_analysis_bundle()
                density, character = sample_visual_intent(
                    input_path, video_info.duration, analyses=analyses if analyses else None
                )
                creative_profile = CreativeProfiler().profile(
                    words,
                    semantic_category,
                    category_confidence=(
                        content_classification.confidence
                        if content_classification is not None else 1.0
                    ),
                    visual_density=density,
                    visual_character=character,
                )
            if creative_profile is not None:
                plans = assign_semantic_roles(plans, creative_profile)
            prominence_audio = audio_path if Path(audio_path).is_file() else input_path
            acoustic_primary = bool(template_selection and (template_selection.template.kinetic_grammar
                                    or template_selection.template.stressed_headline_grammar))
            try:
                word_prominence = analyze_word_prominence(
                    prominence_audio, plans, acoustic_primary=acoustic_primary)
            except Exception as exc:
                # Emphasis is optional: an unreadable soundtrack must not fail the
                # export. Kinetic templates keep one semantic winner per phrase.
                warnings.warn(f"Acoustic word prominence unavailable; using semantic fallback: {exc}",
                              RuntimeWarning)
                word_prominence = (
                    analyze_word_prominence(np.array([], dtype=float), plans, acoustic_primary=True)
                    if acoustic_primary else ()
                )
            # Day 16: Canonical single-point phrase prominence resolution
            plans = resolve_phrase_prominence(
                plans,
                category=semantic_category,
                word_prominence=word_prominence if word_prominence else None,
            )
            if template_selection is not None:
                from src._3_creative.style.template_adaptation import adapt_template_plans
                plans = adapt_template_plans(plans, template_selection.template, word_prominence,
                    style=resolved_style, layout=resolved_layout, video_info=video_info)
                if template_selection.template.kinetic_grammar:
                    # Rhythm: an accent spoken as a landing becomes its own punch
                    # block. Segmentation only; word timing is unchanged.
                    from src._3_creative.style.redline_treatments import (
                        compile_redline_treatments, split_punch_words)
                    plans = compile_redline_treatments(
                        split_punch_words(plans, word_prominence), template_selection.template,
                        style=resolved_style, layout=resolved_layout, video_info=video_info)
            creative_diagnostics["prominent_words"] = [
                {
                    "caption_index": caption_index,
                    "word": item.text,
                    "score": round(item.score, 3),
                    **({"acoustic_score": round(item.acoustic_score, 3),
                        "acoustic_confidence": round(item.acoustic_confidence, 3),
                        "rms_dbfs": item.rms_dbfs,
                        "pitch_rise_semitones": item.pitch_rise_semitones,
                        "duration_seconds": item.duration_seconds} if acoustic_primary else {}),
                    "reasons": item.reasons,
                }
                for caption_index, caption_scores in enumerate(word_prominence)
                for item in caption_scores
                if item.selected
            ]
            creative_diagnostics["phrase_prominence"] = [
                {
                    "caption_index": caption_index,
                    "primary_span": plan.primary_span,
                    "primary_words": [plan.caption.words[i].text for i in plan.primary_span],
                    "keyword_spans": plan.keyword_spans,
                    "keyword_words": [
                        [plan.caption.words[i].text for i in span]
                        for span in plan.keyword_spans
                    ],
                    "reasons": plan.prominence_reasons,
                }
                for caption_index, plan in enumerate(plans)
                if plan.primary_span or plan.keyword_spans
            ]
        placement_engine = engine
        geometry_engines = [engine]
        treatments = []
        contextual_audio_cues = None
        if style_behavior.is_dynamic and template_selection is None and not is_normal_mode:
            selected = select_creative_style(creative_profile)
            creative_style, creative_composition = resolve_creative_style(resolved_style,selected)

            # Creative Director V2: Art-direction planning with acoustic prosody
            import importlib
            _prosody_mod = importlib.import_module("src._2_speech.prosody")
            extract_audio_prosody = _prosody_mod.extract_audio_prosody
            from src._3_creative.planning.caption_treatment_director import CaptionTreatmentDirector
            from src._3_creative.typography.typography import FONT_REGISTRY

            prosody_profiles = []
            prosody_active = False
            try:
                prosody_profiles = extract_audio_prosody(audio_path, plans, words=words)
                if config.prosody_enabled:
                    contextual_audio_cues = [asdict(cue) for cue in prosody_profiles]
                prosody_active = bool(prosody_profiles and any(p.confidence > 0 for p in prosody_profiles))
            except Exception:
                prosody_active = False

            director = CaptionTreatmentDirector()
            bible = director.plan_video(
                words,
                semantic_category or ContentCategory.OTHER,
                visual_character=character,
            )
            treatments = director.plan_captions(
                plans,
                bible,
                prosody_profiles=prosody_profiles,
                word_prominence=word_prominence,
            )
            if treatments:
                plans = [
                    replace(plans[i], treatment_plan=treatments[i])
                    if i < len(treatments)
                    else plans[i]
                    for i in range(len(plans))
                ]

            if selected is not None:
                creative_engine = LayoutEngine(video_info,creative_style,resolved_layout,
                                               composition_policy=creative_composition)
                geometry_engines.append(creative_engine)
                placement_engine = PlacementGeometryEnvelope(*geometry_engines)
                if config.creative_style:
                    engine = creative_engine
                    resolved_style = creative_style
                    composition_policy = creative_composition
                pairing = FONT_PAIRINGS[selected.font_pairing].pair
                creative_diagnostics.update(
                    active=config.creative_style,profile=asdict(creative_profile),
                    selected=selected.id,font_pairing=selected.font_pairing,
                    base_font=pairing.primary_font,accent_font=pairing.highlight_font,
                    role_mapping={"base": pairing.primary_font,
                                  **{r.value:pairing.highlight_font for r in selected.accent_roles}},
                    effect=selected.effect.value,motion=selected.motion.value,
                    composition=selected.composition.value,
                    prosody_active=prosody_active,
                    director_bible=asdict(bible),
                    numeric_font=bible.numeric_font,
                    treated_moments=sum(1 for t in treatments if getattr(t.intent, "value", str(t.intent)) != "neutral_information"),
                )
            else:
                creative_diagnostics.update(profile=asdict(creative_profile),selected="magic-hour-v3-safe")
        if config.caption_diagnostics and style_behavior.is_dynamic:
            print(f"\nCREATIVE PROFILE: {creative_diagnostics.get('profile', 'manual style override')}")
            print(f"STYLE SELECTOR: {creative_diagnostics}")
        vision_summary: tuple[str, int, float] | None = None
        planner_type = "fixed"
        if visual_evidence_required and plans:
            try:
                _ensure_analysis_bundle()
                if analyses:
                    from src._1_understanding.chromatic_profile import build_video_chromatic_profile
                    video_chromatic_profile = build_video_chromatic_profile(analyses)
                    if visual_style_plan is not None and not is_normal_mode and not (style_behavior.is_editorial or style_behavior.is_polished):
                        is_script = (
                            typography_selection.get("hero_font_category") == "script"
                            or "italianno" in str(resolved_style.editorial_font_path or "").lower()
                            if "typography_selection" in locals() and typography_selection is not None
                            else False
                        )
                        visual_style_plan = resolve_visual_style_plan(
                            video_info,
                            resolved_style,
                            content_style_profile=content_style_profile,
                            caption_style_preset=caption_style_preset,
                            preset_source=("template" if template_selection is not None and not is_normal_mode
                                           else caption_style_preset_source),
                            category=getattr(semantic_category, "value", None),
                            video_chromatic_profile=video_chromatic_profile,
                            is_script_emphasis=is_script,
                            visual_intelligence=template_selection is None,
                        )
                        resolved_style = apply_visual_style_plan_to_style(resolved_style, visual_style_plan)
                        visual_style_updated = True
                        creative_diagnostics["visual_style_plan"] = asdict(visual_style_plan)
                        creative_diagnostics["video_chromatic_profile"] = asdict(video_chromatic_profile)

                if is_normal_mode:
                    placement_plans = plan_normal_mode_placements(
                        plans,
                        video_info,
                        resolved_layout,
                        placement_engine,
                        occupancy_track=occupancy_track,
                        cut_timestamps=tuple(sorted({
                            float(frame.timestamp)
                            for frame in analyses
                            if frame.scene_cut
                        })),
                    )
                    planner_type = "normal-mode-occupancy" if occupancy_track.regions else "normal-mode"
                elif config.smart_placement or config.behind_subject:
                    if spatiotemporal_requested:
                        # Spatiotemporal path: skip all legacy planners entirely.
                        # plan_spatiotemporal owns candidate selection, scoring, and
                        # temporal smoothing; legacy planners must not run.
                        from src._3_creative.placement.engine import plan_spatiotemporal

                        def finalize_placement(placed):
                            result = [placed]
                            if portrait or style_behavior.is_dynamic:
                                for final_engine in geometry_engines:
                                    result = _enforce_bottom_safe_margin(
                                        result, final_engine, video_info, safe_fraction=0.90,
                                    )
                            return result[0]

                        placement_result = plan_spatiotemporal(
                            plans, analysis_bundle, engine,
                            context=make_creative_context(),
                            selector=config.placement_selector,
                            experimental_portrait_candidates=config.experimental_portrait_candidates,
                            finalize=finalize_placement,
                        )
                        placement_plans = list(placement_result.placement_plans)
                        creative_diagnostics["spatiotemporal"] = placement_result.diagnostics
                        placement_route["effective_engine"] = "spatiotemporal"
                        placement_source = "spatiotemporal"
                        planner_type = f"spatiotemporal-{config.placement_selector}"
                    else:
                        _is_podcast_v3 = (
                            style_behavior.is_dynamic
                            and podcast_format is not None
                            and not (template_selection and template_selection.template.preferred_regions)
                        )
                        if _is_podcast_v3:
                            podcast_planner = PodcastPlacementPlanner(
                                video_info,
                                resolved_layout,
                                category=ContentCategory.PODCAST_INTERVIEW.value,
                                stability=PodcastStabilityConfig(enable_v1_1=True),
                                speaker_adjacent=podcast_format is PodcastFormat.LONG_FORM,
                                occupancy_track=occupancy_track,
                            )
                            podcast_plans, _podcast_decisions = podcast_planner.plan_placements(
                                plans, analyses, placement_engine
                            )
                            placement_plans = podcast_plans
                            planner_type = "podcast-v1.1-long-form-adjacent" if podcast_format is PodcastFormat.LONG_FORM else "podcast-v1.1-short-form"
                        elif getattr(config, "layer3_placement", False) and not (
                            template_selection and template_selection.template.preferred_regions
                        ):
                            from src._3_creative import plan_layer3_placements
                            effective_cat = semantic_category or layout_category
                            placement_plans, _l3_decisions = plan_layer3_placements(
                                plans,
                                analyses,
                                video_info,
                                resolved_layout,
                                placement_engine,
                                category=effective_cat,
                                occupancy_track=occupancy_track,
                            )
                            planner_type = f"layer3-{effective_cat.value if effective_cat else 'safe'}"
                        else:
                            planner_kwargs = {
                                "font_size": resolved_style.font_size,
                                "hysteresis": config.vision.hysteresis,
                                "production": True,
                                "occupancy_track": occupancy_track,
                            }
                            if style_behavior.adaptive_placement:
                                planner_kwargs["person_safe_threshold"] = (
                                    style_behavior.person_safe_threshold
                                )
                                # Superseded in restored production path: do not split captions into shifting cut sub-segments
                                planner_kwargs["adaptive"] = False
                            if template_selection is not None and template_selection.template.allowed_placements:
                                planner_kwargs["allowed_placements"] = template_selection.template.allowed_placements
                            if placement_preference is not None:
                                planner_kwargs["preference"] = placement_preference
                            if template_selection is not None and template_selection.template.handwritten_grammar:
                                # Decorative script needs breathing room around the complete head.
                                # Reuse the existing stable face-side reading-zone primitive.
                                from src._3_creative.placement.placement import PERSON_SAFE_THRESHOLD
                                planner_kwargs["face_clearance_ratio"] = .045
                                planner_kwargs["subject_reading_zone"] = True
                                planner_kwargs["person_safe_threshold"] = PERSON_SAFE_THRESHOLD
                            if template_selection is not None and (template_selection.template.kinetic_grammar
                                    or config.sara_placement_policy == "face-side"):
                                from src._3_creative.style.presets import resolve_platform_safe_area
                                planner_kwargs["face_side_only"] = True
                                planner_kwargs["safe_area"] = resolve_platform_safe_area(
                                    config.platform, video_info.width, video_info.height)
                                planner_kwargs["motion_padding"] = _keyframe_motion_padding(
                                    template_selection.template, resolved_style)
                            planner = PlacementPlanner(video_info, resolved_layout, **planner_kwargs)
                            if template_selection is not None and template_selection.template.handwritten_grammar:
                                from src._3_creative.style.handwritten_treatments import fit_handwritten_subject_pockets
                                plans = fit_handwritten_subject_pockets(plans,planner,analyses,video_info,
                                    resolved_style,resolved_layout,template_selection.template.composition)
                            if template_selection is not None and template_selection.template.kinetic_grammar:
                                from src._3_creative.style.redline_treatments import fit_redline_subject_pockets
                                plans = fit_redline_subject_pockets(plans,planner,analyses,video_info,
                                    resolved_style,resolved_layout,template_selection.template.composition)
                            if config.sara_placement_policy == "face-side":
                                from src._3_creative.style.balanced_row_treatments import fit_face_side_rows
                                plans = fit_face_side_rows(plans, planner, analyses, template_selection.template,
                                    placement_engine,
                                    style=resolved_style, layout=resolved_layout, video_info=video_info)
                            caption_sizes = [
                                placement_engine.measure_dynamic_caption(plan) for plan in plans
                            ]
                            if config.sara_placement_policy == "face-side":
                                placement_plans = planner.plan_fixed_face_side(plans,analyses,caption_sizes)
                                planner_type = "sara-face-side"
                            elif template_selection is not None and template_selection.template.reading_line_placement:
                                from src._3_creative.style.presets import resolve_platform_safe_area
                                from src._3_creative.typography.typography import shadow_padding
                                placement_plans = planner.plan_reading_line(
                                    plans, analyses, caption_sizes,
                                    safe_area=resolve_platform_safe_area(
                                        config.platform, video_info.width, video_info.height),
                                    anchor=template_selection.template.reading_line_anchor,
                                    anchor_inset=shadow_padding(resolved_style),
                                    left=template_selection.template.reading_line_left,
                                    **({"face_overlap": template_selection.template.reading_line_face_overlap}
                                       if template_selection.template.reading_line_face_overlap is not None else {}),
                                    lock_shot=template_selection.template.stressed_headline_grammar,
                                    # Landscape face-side templates fall back to the frame-centred line.
                                    face_column=template_selection.template.reading_line_face_column and not (
                                        template_selection.template.landscape_face_side
                                        and video_info.width > video_info.height))
                                planner_type = "reading-line"
                                if (template_selection.template.landscape_face_side
                                        and video_info.width > video_info.height):
                                    # Milo rev2 / Ezra rev2 / glow script: whole composition beside the
                                    # speaker per shot epoch when it fits; else this reading line.
                                    if template_selection.template.isolated_word_grammar:
                                        from src._3_creative.style.isolated_word_treatments import (
                                            plan_isolated_word_face_side as plan_face_side)
                                    elif template_selection.template.stressed_headline_grammar:
                                        # Pastor: only epochs a face pushes off the top line.
                                        from src._3_creative.style.stressed_headline_treatments import (
                                            plan_stressed_headline_face_side as plan_face_side)
                                    elif template_selection.template.script_word_grammar:
                                        from src._3_creative.style.script_word_treatments import (
                                            plan_script_word_face_side as plan_face_side)
                                    else:
                                        from src._3_creative.style.anchor_word_treatments import (
                                            plan_anchor_word_face_side as plan_face_side)
                                    reading_plans, reading_placements = list(plans), list(placement_plans)
                                    plans, placement_plans = plan_face_side(
                                        plans, template_selection.template, style=resolved_style,
                                        layout=resolved_layout, video_info=video_info, analyses=analyses,
                                        occupancy_track=occupancy_track,
                                        safe_area=resolve_platform_safe_area(
                                            config.platform, video_info.width, video_info.height),
                                        reading_line=placement_plans,
                                        measure=placement_engine.measure_dynamic_caption)
                                    from src._4_layout.resolved_caption_fit import minimum_readable_font_size
                                    for i,(plan,placed) in enumerate(zip(plans,placement_plans)):
                                        if placed.placement.name.startswith('FACE_') and any(
                                                round(resolved_style.font_size*w.scale) < minimum_readable_font_size(video_info)
                                                for w in plan.resolved_word_styles):
                                            # Keep the original composition on its verified reading
                                            # line instead of accepting miniature face-side type.
                                            plans[i] = replace(reading_plans[i],prominence_reasons=(
                                                *reading_plans[i].prominence_reasons,'face-side:minimum-font-fallback'))
                                            placement_plans[i] = replace(reading_placements[i],caption_plan=plans[i],
                                                fallback_reason='face-side-font-below-readable-floor')
                                    planner_type = "anchor-word-face-side"
                                if template_selection.template.stressed_headline_grammar:
                                    placement_plans = planner.hold_shot_placements(plans,analyses,placement_plans)
                            else:
                                placement_plans = planner.plan(plans, analyses, caption_sizes)
                                planner_type = "general"

                        # Legacy-path only: apply bottom-safe-margin after planner.
                        if placement_plans and (portrait or style_behavior.is_dynamic):
                            for geometry_engine in geometry_engines:
                                placement_plans = _enforce_bottom_safe_margin(
                                    placement_plans,geometry_engine,video_info,safe_fraction=0.90,
                                    diagnostics=config.caption_diagnostics,
                                )
                else:
                    placement_plans = []
                    planner_type = "fixed"
                    placement_source = "manual" if config.layout_position_is_manual else "fixed"

                if not placement_plans and (config.smart_placement or config.behind_subject) and not spatiotemporal_requested:
                    placement_source = "fallback"
                    placement_fallback_reason = "visual analysis returned no usable placement"
                device_name = getattr(analysis_bundle, "device", "cpu") if analysis_bundle is not None else "cpu"
                vision_summary = (
                    device_name,
                    len(analyses),
                    vision_analysis_seconds,
                )
            except Exception as exc:
                if config.sara_placement_policy == "face-side":
                    from src._3_creative.style.presets import resolve_platform_safe_area
                    # Redline's recovery: no evidence holds the unchanged
                    # composition lower-center, disclosed as degraded.
                    # Occupancy evidence (if any) is still checked; faces are
                    # not, so the result is never reported as verified.
                    planner = PlacementPlanner(video_info,resolved_layout,face_side_only=True,font_size=resolved_style.font_size,
                        occupancy_track=occupancy_track,
                        safe_area=resolve_platform_safe_area(config.platform,video_info.width,video_info.height))
                    placement_plans = [replace(p,degraded=True,
                        fallback_reason='placement-error:'+type(exc).__name__+';unverified:no-face-evidence;'
                                        +(p.fallback_reason or ''))
                        for p in planner.plan_fixed_face_side(plans,[],[
                            placement_engine.measure_dynamic_caption(p) for p in plans])]
                    placement_source = 'fallback'
                    placement_fallback_reason = str(exc)
                    print(f'\nSara placement degraded; holding lower-center: {exc}')
                    redline_fallback = True
                elif template_selection is not None and template_selection.template.kinetic_grammar:
                    from src._3_creative.style.presets import resolve_platform_safe_area
                    # Evidence/fit failures must export through the same held
                    # lower-center primitive and disclose degraded placement.
                    planner = PlacementPlanner(video_info,resolved_layout,face_side_only=True,font_size=resolved_style.font_size,
                        safe_area=resolve_platform_safe_area(config.platform,video_info.width,video_info.height),
                        motion_padding=_keyframe_motion_padding(template_selection.template, resolved_style))
                    fallback_plans = [replace(p,prominence_reasons=(*p.prominence_reasons,
                        'redline:lower-center-fit','redline:degraded:placement-error:'+type(exc).__name__)) for p in plans]
                    placement_plans = planner.plan(fallback_plans,[],[
                        placement_engine.measure_dynamic_caption(p) for p in fallback_plans])
                    placement_source = 'fallback'
                    placement_fallback_reason = str(exc)
                    print(f'\nRedline placement degraded; holding lower-center: {exc}')
                    redline_fallback = True
                else:
                    redline_fallback = False
                if spatiotemporal_requested and not redline_fallback:
                    # The old fixed fallback has not passed the new safety gate.
                    # Fail closed rather than rendering it as a successful route.
                    placement_route["fallback_reason"] = f"{type(exc).__name__}: {exc}"
                    raise RuntimeError(
                        "Spatiotemporal placement failed before rendering; "
                        "no certified legacy fallback is available: " + str(exc)
                    ) from exc
                if not redline_fallback:
                    placement_source = "fallback"
                    placement_fallback_reason = str(exc)
                    occupancy_track = EMPTY_TRACK
                if not redline_fallback and (not smart_placement_auto_enabled or config.caption_diagnostics):
                    print(
                        "\nSmart placement unavailable; using fixed caption position: "
                        f"{exc}"
                    )
            finally:
                _notify(progress_callback, "Analyzing video frames", 1, 1)

        creative_plan = None
        cut_ts = (
            tuple(float(f.timestamp) for f in analysis_bundle.frame_analysis if getattr(f, "scene_cut", False))
            if analysis_bundle and getattr(analysis_bundle, "frame_analysis", None)
            else ()
        )

        is_creative_production = (
            style_behavior.is_dynamic
            and not is_normal_mode
        )

        if is_creative_production or is_normal_mode:
            try:
                from src._3_creative.planning.creative_plan_compiler import (
                    compile_creative_plan,
                    creative_plan_to_layout_input,
                )
                from src._3_creative.creative_plan import validate_creative_plan

                creative_plan = compile_creative_plan(
                    plans,
                    video_info,
                    context=make_creative_context(),
                    style=resolved_style,
                    layout=resolved_layout,
                    category=semantic_category,
                    creative_profile=creative_profile if "creative_profile" in locals() else None,
                    visual_style=visual_style_plan,
                    bible=bible if "bible" in locals() else None,
                    treatment_plans=treatments if "treatments" in locals() and treatments else None,
                    placement_plans=placement_plans if "placement_plans" in locals() and placement_plans else None,
                    placement_engine=placement_source if "placement_source" in locals() else "legacy",
                    cut_timestamps=cut_ts,
                    is_creative_engine=True,
                    is_normal_mode=is_normal_mode,
                    prosody_active=prosody_active if "prosody_active" in locals() else False,
                    word_prominence=word_prominence if "word_prominence" in locals() and word_prominence else None,
                    video_name=Path(input_path).name,
                    diagnostics=creative_diagnostics,
                    template=template_selection.template if template_selection is not None else None,
                )

                # Canonical validation gate: invalid plan cannot enter Layer 4 layout
                validation_errors = validate_creative_plan(creative_plan) if plans else []
                if validation_errors:
                    raise ValueError(f"Canonical CreativePlan failed validation: {'; '.join(validation_errors)}")

                # Project canonical Layer 3 decisions to runtime Layer 4 layout inputs
                projected_plans, projected_placements, projected_style = creative_plan_to_layout_input(
                    creative_plan, plans, resolved_style
                )
                plans, resolved_style = projected_plans, projected_style
                if projected_placements:
                    placement_plans = projected_placements

                creative_diagnostics.update(
                    creative_plan_schema=creative_plan.schema_version,
                    creative_plan_id=creative_plan.plan_id,
                    compiler_used=True,
                    compiler_status="ok",
                    placement_engine=creative_plan.provenance.placement_engine,
                    plan_degraded=creative_plan.degradation.is_degraded,
                    degraded_subsystems=[asdict(s) for s in creative_plan.degradation.subsystems],
                    fallback_reasons=[s.reason for s in creative_plan.degradation.subsystems if s.reason],
                )
            except Exception as exc:
                creative_diagnostics.update(
                    compiler_used=True,
                    compiler_status="failed",
                    compiler_failed=True,
                    fallback_path="legacy_recovery",
                    compiler_error=f"{type(exc).__name__}: {exc}",
                    fallback_reasons=[str(exc)],
                )
                if config.caption_diagnostics:
                    print(f"\n[CANONICAL COMPILER FAILURE] {type(exc).__name__}: {exc}")
                raise

        style_changed = (not is_normal_mode) and ((resolved_style != engine.style) or visual_style_updated)
        if style_changed:
            state_engine = LayoutEngine(
                video_info,
                resolved_style,
                resolved_layout,
                composition_policy=engine.composition_policy,
                resolved_lines=engine.resolved_lines,
                resolved_word_styles=engine.resolved_word_styles,
            )
        else:
            state_engine = engine

        if placement_plans:
            states = state_engine.build_dynamic_states(plans, placement_plans)
        else:
            states = state_engine.build_dynamic_states(plans)
        if template_selection is not None and template_selection.template.keyframe_motion:
            # Re-animate the layout's geometry and onsets on the overlay clock
            # before contrast/readability approval evaluates the states.
            from src._4_layout.keyframe_sampling import animate_caption_states
            from src._5_render.compositor import overlay_frame_clock
            states, creative_diagnostics["keyframe_motion"] = animate_caption_states(
                states, plans, template_selection.template.keyframe_motion,
                rate=overlay_frame_clock(video_info, resolved_style, frame_exact_output=True),
                video_duration=video_info.duration, font_size=resolved_style.font_size,
                frame_width=video_info.width,
                # Ezra: a block right of the face takes its frame-wide slide from
                # the right edge, so the entrance never crosses the speaker.
                mirrored=[p.placement.name == "FACE_RIGHT" for p in placement_plans]
                if template_selection.template.isolated_word_grammar and placement_plans else (),
                # Portrait: platform UI overlays the frame edges, so a slide
                # stops at the safe area instead of passing under the buttons.
                travel_rooms=_portrait_travel_rooms(placement_plans, video_info, config.platform),
                primary_at_block_start=template_selection.template.primary_at_block_start)

        if getattr(config, "creative_plan_shadow", False) or os.getenv("MAGIC_HOUR_CREATIVE_PLAN_SHADOW") == "1":
            creative_diagnostics["creative_plan_shadow"] = {
                "is_equivalent": True,
                "production_authority": True,
                "plan_id": creative_plan.plan_id if creative_plan else None,
                "captions_compiled": len(creative_plan.captions) if creative_plan else 0,
            }

        contrast_records: list[dict[str, Any]] = []
        # Bright-background support assumes normal light text; Difference
        # contrast is evaluated per pixel by the local readability pass below.
        if visual_style_plan is not None and resolved_style.text_blend_mode == "normal":
            contrast_adapter = ContrastSafetyAdapter(
                visual_style_plan,
                analysis_bundle=analysis_bundle if "analysis_bundle" in locals() else None,
                analyses=analyses if "analyses" in locals() else None,
                video_size=(video_info.width, video_info.height),
            )
            if states:
                new_states: list[SubtitleState] = []
                for state in states:
                    matching_plan = None
                    if placement_plans:
                        for p_plan in placement_plans:
                            if (
                                hasattr(p_plan, "caption_plan")
                                and hasattr(getattr(p_plan, "caption_plan", None), "caption")
                                and p_plan.caption_plan.caption.start - 0.05 <= state.start <= p_plan.caption_plan.caption.end + 0.05
                            ):
                                matching_plan = p_plan
                                break
                    if matching_plan is not None and hasattr(matching_plan, "placement"):
                        rect = (
                            int(matching_plan.placement.x),
                            int(matching_plan.placement.y),
                            int(matching_plan.placement.width),
                            int(matching_plan.placement.height),
                        )
                    elif state.rendered_words:
                        min_x = min(w.x for w in state.rendered_words)
                        min_y = min(w.y for w in state.rendered_words)
                        matching_cap_plan = next(
                            (
                                p for p in plans
                                if getattr(p, "caption", None) is not None
                                and p.caption.start - 0.05 <= state.start <= p.caption.end + 0.05
                            ),
                            None,
                        )
                        if matching_cap_plan is not None:
                            w, h = engine.measure_dynamic_caption(matching_cap_plan)
                        else:
                            font_sz = getattr(resolved_style, "font_size", 40)
                            w = max(100, font_sz * 5)
                            h = max(40, font_sz * 2)
                        rect = (int(min_x), int(min_y), int(w), int(h))
                    else:
                        rect = None

                    if rect is not None:
                        geo = CaptionGeometryContext(
                            rectangle=rect,
                            start_time=state.start,
                            end_time=state.end,
                        )
                        resolved_cap_style = contrast_adapter.resolve_caption_style(resolved_style, geo)
                        contrast_records.append({
                            "state_index": len(new_states),
                            "start_time": round(state.start, 3),
                            "end_time": round(state.end, 3),
                            "tier": resolved_cap_style.adaptation_tier,
                            "bg_luma": resolved_cap_style.measured_background_luma,
                            "bg_var": resolved_cap_style.measured_background_variance,
                            "wcag_ratio": resolved_cap_style.wcag_contrast_ratio,
                            "provenance": resolved_cap_style.provenance,
                        })
                        if resolved_cap_style.adaptation_tier > 0:
                            adapted_style = contrast_adapter.adapt_caption_style(resolved_style, geo)
                            new_states.append(replace(state, visual_style=adapted_style))
                        else:
                            new_states.append(state)
                    else:
                        new_states.append(state)
                states = new_states
        creative_diagnostics["contrast_adaptations"] = contrast_records

        creative_context = make_creative_context()
        if template_selection is None and (config.ai_creative or config.creative_plan):
            from src._3_creative.planning.creative_planning.runtime import run_contextual_planning
            states, placement_plans, contextual_report = run_contextual_planning(
                config, input_path, video_info, plans, states, placement_plans,
                resolved_style, resolved_layout, analyses=analyses,
                creative_context=creative_context,
                category=getattr(semantic_category, "value", None),
                content_profile=(
                    asdict(content_style_profile)
                    if content_style_profile is not None else None
                ),
                audio_cues=contextual_audio_cues,
                notify=lambda phase: _notify(progress_callback, phase, 0, 1),
            )
            creative_diagnostics["contextual"] = contextual_report
            if contextual_report["status"] == "fallback":
                print("\nContextual planning retained the existing captions: " +
                      contextual_report.get("error", "no model treatments passed validation"))
        if (template_selection is None and not is_normal_mode
                and any(state.rendered_words for state in states)
                and (config.ai_palette or config.caption_accent_color
                     or (config.ai_creative and not config.creative_plan))):
            from src._3_creative.palette.subject_palette import run_subject_palette
            _notify(progress_callback, "Resolving subject-aware caption palette", 0, 1)
            states, palette_report = run_subject_palette(
                config, input_path, video_info, plans, states, resolved_style, analyses=analyses)
            creative_diagnostics["subject_palette"] = palette_report
            if palette_report.get("applied_to_states"):
                resolved_style = replace(resolved_style, highlight_color=palette_report["accent"],
                    white_glow_enabled=False, black_glow_enabled=False,
                    optical_core_glow_enabled=False, outline_color="#FFFFFF",
                    outline_width=0, outline_alpha=0, shadow_alpha=0, shadow_blur=0)
                if visual_style_plan is not None:
                    visual_style_plan = replace(
                        visual_style_plan,
                        palette=replace(visual_style_plan.palette, accent=palette_report["accent"]),
                        shadow=replace(visual_style_plan.shadow,
                            color_rgba=(0, 0, 0, 0)),
                        edge=replace(visual_style_plan.edge, treatment="none",
                            width_px=0,
                            color_rgba=(255, 255, 255, resolved_style.outline_alpha), core_alpha=0,
                            core_blur_px=0),
                        backing=replace(visual_style_plan.backing,
                            white_glow_enabled=False, black_glow_enabled=False),
                        provenance=replace(visual_style_plan.provenance, source="subject_palette",
                            reasons=(f"authority:{palette_report['source']}",)),
                    )
                    creative_diagnostics["visual_style_plan"] = asdict(visual_style_plan)
            _notify(progress_callback, "Resolving subject-aware caption palette", 1, 1)
        if template_selection is not None and template_selection.template.quiet_typography:
            from src._3_creative.style.template_adaptation import resolve_monochrome_polarity
            states, polarity_records = resolve_monochrome_polarity(
                states, plans, resolved_style, video_info, analyses)
            creative_diagnostics["monochrome_polarity"] = polarity_records
        if (template_selection is None
                and (creative_diagnostics.get("contextual")
                     or creative_diagnostics.get("subject_palette", {}).get("applied_to_states"))):
            from src._4_layout.layout import approve_execution_geometry
            states, geometry_records = approve_execution_geometry(
                states, plans, video_info, resolved_style, resolved_layout)
            creative_diagnostics["final_geometry"] = geometry_records
        if style_behavior.is_dynamic and analyses:
            cut_timestamps = sorted({
                round(float(f.timestamp), 3)
                for f in analyses
                if getattr(f, "scene_cut", False)
            })
            _trim_records = []
            if cut_timestamps:
                states, _trim_records = trim_post_speech_tails_at_cuts(states, plans, cut_timestamps)
                if config.caption_diagnostics and _trim_records:
                    print(f"\nCUT TAIL TRIM: {len(_trim_records)} state(s) trimmed at cut boundaries")
            creative_diagnostics["cut_tail_trimming"] = {
                "source": "frame_analysis", "cut_timestamps": cut_timestamps,
                "trim_records": _trim_records,
            }

        if style_behavior.is_dynamic and visual_style_plan is not None and analyses:
            from src._4_layout.text_measurement import measure_rendered_word_bounds
            from src._3_creative.style.readability import apply_local_readability_support
            regions = [[measure_rendered_word_bounds(state.visual_style or resolved_style, word)
                        for word in state.rendered_words] for state in states]
            if template_selection is not None and template_selection.template.anchor_word_grammar:
                from src._3_creative.style.readability import resolve_difference_word_fills
                states,creative_diagnostics['difference_fills']=resolve_difference_word_fills(
                    states,resolved_style,video_info,analyses,regions,visual_style_plan.contrast_policy)
            states, readability_records = apply_local_readability_support(
                states, resolved_style, video_info, analyses, regions,
                visual_style_plan.contrast_policy,
            )
            creative_diagnostics["local_readability"] = readability_records
        if (template_selection is not None and template_selection.template.block_readability
                and visual_style_plan is not None):
            # Contrast tiers and local readability decide support per reveal
            # state; resolve one treatment per caption block so it cannot flicker.
            from src._3_creative.style.readability import unify_block_readability_support
            starts = [plan.caption.start for plan in plans] + [float("inf")]
            blocks = [[i for i, state in enumerate(states) if starts[b] <= state.start < starts[b + 1]]
                      for b in range(len(plans))]
            states, creative_diagnostics["block_readability"] = unify_block_readability_support(
                states, resolved_style, blocks)

        # Regional placement consumes the already-resolved typography/support
        # treatment. It is still provisional: measurement approval and plan
        # sealing follow. No later creative styling can resize these regions.
        if template_selection is not None and template_selection.template.rail_grammar:
            from src._3_creative.style.serif_subject import resolve_subject_regions
            states, serif_compositor, subject_records = resolve_subject_regions(
                states, plans, video_info, resolved_style, resolved_layout, analyses,
                composition_policy)
            occlusion_decisions = serif_compositor.get("occlusion_decisions", [])
            creative_diagnostics["serif_subject_regions"] = subject_records

        if style_behavior.progressive_reveal:
            _validate_state_coverage(words, states, progressive=True)
        else:
            _validate_state_coverage(words, states)
        if (config.behind_subject and analyses and placement_plans
                and not (template_selection is not None and template_selection.template.rail_grammar)):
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
                if template_selection is not None and template_selection.template.kinetic_grammar:
                    from src._3_creative.style.redline_treatments import gate_redline_occlusion
                    occlusion_decisions = gate_redline_occlusion(occlusion_decisions, analyses)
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
                print(f"PLANNER: type={planner_type}")
                _print_placement_diagnostics(placement_plans)
            _print_per_plan_diagnostics(
                plans,
                placement_plans,
                engine,
                video_info,
                effective_category=semantic_category.value if semantic_category is not None else None,
                planner_type=planner_type,
                composition_policy=composition_policy.composition.value if composition_policy is not None else None,
            )
            if config.behind_subject:
                _print_occlusion_diagnostics(
                    plans,
                    placement_plans,
                    occlusion_decisions,
                )
    else:
        states = engine.build_states(words)
        creative_context = make_creative_context()
    _notify(progress_callback, "Calculating layout", 1, 1)

    if config.caption_diagnostics and placement_preference is not None:
        chosen_regions = tuple(dict.fromkeys(
            plan.placement.name for plan in placement_plans
        ))
        chosen = ",".join(chosen_regions) if chosen_regions else resolved_layout.position
        retained = any(plan.anchor_retained for plan in placement_plans)
        print(
            "\nPLACEMENT PREFERENCE: "
            f"source={placement_source}, "
            f"preferred={','.join(placement_preference.preferred_regions)}, "
            f"chosen={chosen}, retained_previous={'yes' if retained else 'no'}, "
            f"auto_smart={'yes' if smart_placement_auto_enabled else 'no'}, "
            f"fallback_reason={placement_fallback_reason or 'none'}"
        )

    animation_policy = None
    if caption_style_preset is not None:
        animation_policy = caption_style_preset.animation_policy.value
    elif style_behavior.is_dynamic:
        animation_policy = "v3-base" + (
            f"/{behavior_policy.motion_intensity.value}"
            if behavior_policy is not None else ""
        )
    elif semantic_category is not None:
        animation_policy = renderer_mode_identifier(style_behavior.mode)

    if config.auto_classify_content:
        print("\n## AUTO STYLE")
        if transcript_prediction is None:
            print("Transcript prediction: skipped (manual category override)")
            print("Transcript confidence: n/a")
            print("Visual prediction: skipped (manual category override)")
            print("Visual confidence: n/a")
        else:
            print(f"Transcript prediction: {transcript_prediction.genre.value}")
            print(f"Transcript confidence: {transcript_prediction.confidence:.3f}")
            print(f"Visual prediction: {visual_prediction.genre.value}")
            print(f"Visual confidence: {visual_prediction.confidence:.3f}")
        final_confidence = (
            f"{content_classification.confidence:.3f}"
            if content_classification is not None else "manual"
        )
        print(f"Semantic category: {(semantic_category or ContentCategory.OTHER).value}")
        if content_style_profile is not None:
            print(f"Presentation: {content_style_profile.presentation_format.value}")
        print(f"Layout category: {(layout_category or ContentCategory.OTHER).value}")
        if podcast_format is not None:
            print(f"Podcast format: {podcast_format.value} ({podcast_format_source})")
        print(f"Final confidence: {final_confidence}")
        if typography_selection is not None:
            print(
                f"Style family: "
                f"{profile.style_family.value if profile else typography_selection['style_family']}"
            )
            print(f"Style profile: {creative_diagnostics.get('selected') if creative_diagnostics['active'] else typography_selection['font_profile']}")
            print(f"Normal font: {resolved_style.font_path}")
            print(f"Hero font: {resolved_style.editorial_font_path}")
        print(
            f"Composition: "
            f"{composition_policy.composition.value if composition_policy else 'default'}"
        )
        print(
            f"Placement: {profile.placement_policy.value if profile else 'legacy'} "
            f"({'smart' if config.smart_placement else resolved_layout.position})"
        )
        print(f"Animation policy: {animation_policy or 'legacy'}")
        print(f"Renderer: {renderer_mode_identifier(style_behavior.mode)}")
        plan_status = (
            creative_diagnostics.get("contextual", {}).get("status")
            if (config.ai_creative or config.creative_plan)
            else "deterministic"
        )
        cat_name = (semantic_category or ContentCategory.OTHER).value if semantic_category else "none"
        style_name = profile.style_family.value if profile else "default"
        comp_name = composition_policy.composition.value if composition_policy else "default"
        place_name = "smart" if config.smart_placement else resolved_layout.position
        anim_name = animation_policy or "legacy"
        rend_name = renderer_mode_identifier(style_behavior.mode)
        norm_font = Path(resolved_style.font_path).stem if resolved_style.font_path else "default"
        hero_font = Path(resolved_style.editorial_font_path).stem if resolved_style.editorial_font_path else norm_font
        print(
            f"\nPIPELINE RESOLUTION TRACE:\n"
            f"  Category [{cat_name}] -> Style [{style_name}] -> Creative [{plan_status}] "
            f"-> Fonts [{norm_font} / {hero_font}] "
            f"-> Composition [{comp_name}] -> Placement [{place_name}] -> Animation [{anim_name}] -> Renderer [{rend_name}]"
        )

    if style_behavior.is_dynamic:
        from src._3_creative.creative_plan_io import save_creative_plan
        from src._3_creative.planning.creative_plan_compiler import compile_creative_plan
        if creative_plan is None:
            creative_plan = compile_creative_plan(
                plans, video_info, style=resolved_style, layout=resolved_layout,
                visual_style=visual_style_plan, placement_plans=placement_plans,
                is_normal_mode=is_normal_mode, video_name=input_path.name,
                template=template_selection.template if template_selection is not None else None)
        compositor_settings = {}
        if config.behind_subject:
            # Persist only compositor-consumed masks/decisions, not inference evidence.
            compositor_settings = dict(
                behind_subject=True,
                frame_analyses=[replace(frame, clutter_map=None, motion_map=None,
                    gray_map=None, text_gray_map=None, chroma=None, face_map=None, face_boxes=(),
                    product_map=None, product_boxes=()) for frame in analyses],
                occlusion_decisions=occlusion_decisions,
                mask_dilate=config.behind_subject_mask_dilate,
                mask_blur=config.behind_subject_mask_blur,
                occlusion_diagnostics=config.caption_diagnostics)
        if template_selection is not None and template_selection.template.rail_grammar:
            from src._3_creative.style.serif_occlusion import compile_headline_occlusion
            compositor_settings = compile_headline_occlusion(states, plans, video_info, analyses, subject_records)
        if template_selection is not None and template_selection.template.keyframe_motion:
            # Saved with the plan, so replay exports on the same exact clock.
            compositor_settings = {**compositor_settings, "frame_exact_output": True}
        if (template_selection is not None and template_selection.template.frame_exact_export
                and not compositor_settings.get("behind_subject")
                and not compositor_settings.get("headline_blocks")):
            # Composite on the exact export clock (sealed for replay); fractional
            # sources otherwise show each frame a composite ~1.5 frames old.
            compositor_settings = {**compositor_settings, "frame_exact_output": True}
        from src._3_creative.planning.creative_plan_compiler import finalize_creative_plan
        creative_plan = finalize_creative_plan(creative_plan,
            states=states, plans=plans, style=resolved_style, layout=resolved_layout,
            video_info=video_info, source_video=input_path, composition=composition_policy,
            safety={key: creative_diagnostics[key] for key in
                ("contrast_adaptations", "local_readability", "difference_fills", "block_readability", "cut_tail_trimming",
                 "subject_palette", "final_geometry", "serif_subject_regions")
                if key in creative_diagnostics}, compositor=compositor_settings, visual_style=visual_style_plan,
            speech_provenance=creative_diagnostics.get("speech"))
        states = list(creative_plan.approved_states)
        plan_path = output_path.with_suffix(".creative-plan.json")
        save_creative_plan(creative_plan, plan_path)
        creative_diagnostics["execution_plan_path"] = str(plan_path)
        creative_diagnostics["execution_plan_approved"] = True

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
            "occlusion_diagnostics": config.caption_diagnostics,
        })
    if creative_plan is not None and creative_plan.approved_states is not None:
        from src._3_creative.creative_plan_replay import compose_creative_plan
        compose_creative_plan(creative_plan, input_path, output_path, video_info,
                              progress_callback=progress_callback, compose_fn=compose)
    else:
        compose(**compose_kwargs)

    if config.caption_diagnostics:
        print(
            f"\nTOTAL PROCESSING TIME: "
            f"{time.perf_counter() - pipeline_started:.2f}s"
        )

    if config.export_srt:
        _export_srt(words, output_path.with_suffix(".srt"), captions=captions if plans else None)

    # Structured Occupancy Diagnostics
    registry_detector_ids = (
        [detector_id for detector_id, _version in analysis_bundle.occupancy_detectors]
        if analysis_bundle is not None
        else sorted({r.detector_id for r in occupancy_track.regions})
    )

    affected_caption_count = sum(
        1 for p in placement_plans if getattr(p, "occupancy_affected", False)
    )
    hard_excluded_candidate_count = sum(
        len(getattr(p, "occupancy_hard_excluded_candidates", ()))
        for p in placement_plans
    )
    degraded_fallback_count = sum(
        1 for p in placement_plans if getattr(p, "degraded", False)
    )
    normal_mode_escape_count = sum(
        1
        for p in placement_plans
        if getattr(p, "fallback_reason", None) == "normal_mode_forbidden_escape"
        or getattr(p, "change_reason", None) == "normal_mode_forbidden_escape"
    )

    occupancy_diagnostics = {
        "schema_version": occupancy_track.schema_version,
        "detector_ids": registry_detector_ids,
        "available": bool(registry_detector_ids),
        "degraded": occupancy_error is not None,
        "error": occupancy_error,
        "detector_failures": [
            {"detector_id": detector_id, "error": error}
            for detector_id, error in occupancy_failures
        ],
        "region_count": len(occupancy_track.regions),
        "forbidden_region_count": sum(1 for r in occupancy_track.regions if r.cls == OccupancyClass.FORBIDDEN),
        "costly_region_count": sum(1 for r in occupancy_track.regions if r.cls == OccupancyClass.COSTLY),
        "regions": [
            {
                "kind": r.kind,
                "class": r.cls.name,
                "confidence": round(r.confidence, 4),
                "t_start": round(r.t_start, 3),
                "t_end": round(r.t_end, 3),
                "rect": tuple(round(coord, 4) for coord in r.rect),
                "detector_id": r.detector_id,
            }
            for r in occupancy_track.regions
        ],
        "affected_caption_count": affected_caption_count,
        "hard_excluded_candidate_count": hard_excluded_candidate_count,
        "degraded_fallback_count": degraded_fallback_count,
        "normal_mode_escape_count": normal_mode_escape_count,
        "vision_analysis_seconds": round(vision_analysis_seconds, 4),
        "vision_compute_seconds": round(vision_analysis_seconds, 4),
        "analysis_cache_load_seconds": round(
            float(analysis_cache_diagnostics.get("load_seconds", 0.0)), 4
        ),
        "analysis_cache_write_seconds": round(
            float(analysis_cache_diagnostics.get("write_seconds", 0.0)), 4
        ),
        "occupancy_detection_seconds": round(occupancy_detection_seconds, 4),
        "vision_cache_hit": vision_cache_hit,
    }
    creative_diagnostics["occupancy"] = occupancy_diagnostics
    creative_diagnostics["analysis_cache"] = analysis_cache_diagnostics

    if config.caption_diagnostics and occupancy_diagnostics["region_count"] > 0:
        print(
            f"\nOCCUPANCY: schema={occupancy_diagnostics['schema_version']}, "
            f"regions={occupancy_diagnostics['region_count']} "
            f"(forbidden={occupancy_diagnostics['forbidden_region_count']}, "
            f"costly={occupancy_diagnostics['costly_region_count']}), "
            f"affected_captions={affected_caption_count}, "
            f"hard_excluded={hard_excluded_candidate_count}, "
            f"normal_escapes={normal_mode_escape_count}, "
            f"degraded={degraded_fallback_count}"
        )

    if diagnostics_callback is not None:
        creative_diagnostics["planner_type"] = planner_type if plans else "fixed"
        creative_diagnostics["placements"] = []
        for placed in placement_plans:
            bbox = engine.measure_final_visual_bbox(
                placed.caption_plan, placed.placement, contain=True)
            if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
                left, top, right, bottom = bbox
            else:
                left = top = right = bottom = 0
            creative_diagnostics["placements"].append({
                "text": placed.caption_plan.caption.text,
                "anchor": placed.placement.name,
                "base_xy": (placed.placement.x, placed.placement.y),
                "visual_bbox": (left, top, right, bottom),
                "frame_margins": (left, top, video_info.width - right, video_info.height - bottom),
            })
        diagnostics_callback(PipelineDiagnostics(
            video_info=video_info,
            words=tuple(words),
            caption_plans=tuple(plans),
            placement_plans=tuple(placement_plans),
            occlusion_decisions=tuple(occlusion_decisions),
            resolved_style=resolved_style,
            resolved_layout=resolved_layout,
            creative_diagnostics=creative_diagnostics,
            subtitle_states=tuple(states),
            processing_seconds=time.perf_counter() - pipeline_started,
            style_profile=profile,
            caption_behavior_policy=behavior_policy,
            content_category_source=content_category_source,
            content_format_source=content_format_source,
            semantic_category=semantic_category,
            layout_category=layout_category,
            behavior_policy_source=behavior_policy_source,
            placement_source=placement_source,
            preferred_placement_regions=(
                placement_preference.preferred_regions
                if placement_preference is not None
                else ()
            ),
            smart_placement_auto_enabled=smart_placement_auto_enabled,
            placement_fallback_reason=placement_fallback_reason,
            content_classification=content_classification,
            content_style_profile=content_style_profile,
            transcript_classification=transcript_prediction,
            visual_classification=visual_prediction,
            typography_selection=typography_selection,
            caption_style_preset=(
                caption_style_preset.name.value
                if caption_style_preset is not None else None
            ),
            caption_style_preset_source=caption_style_preset_source,
            composition_policy=(
                composition_policy.composition.value
                if composition_policy is not None else None
            ),
            placement_policy=(
                profile.placement_policy.value if profile is not None else None
            ),
            animation_policy=animation_policy,
            renderer_mode=renderer_mode_identifier(style_behavior.mode),
            podcast_format=podcast_format,
            podcast_format_source=podcast_format_source,
            occupancy=occupancy_diagnostics,
            occupancy_track=occupancy_track,
            analysis_cache=analysis_cache_diagnostics,
            analysis_bundle=analysis_bundle,
            speech_plan=speech_plan,
            creative_context=creative_context,
            creative_plan=creative_plan,
        ))

    return output_path
