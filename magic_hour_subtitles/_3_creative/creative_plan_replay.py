"""Deterministic offline replay and rendering boundary for CreativePlan.

Phase 2E Stage 4: Replay boundary.
Executes Layer 4 Layout and Layer 5 Rendering from a serialized or in-memory
CreativePlan without re-running Layer 0-3 media analysis or intelligence.

Core Invariants:
- Separation of media access vs media analysis:
    Media access (decoding video frames / metadata for compositing) is permitted.
    Media analysis (vision models, Whisper ASR, audio tone, LLMs) is STRICTLY PROHIBITED.
- Pure Layer 3/4/5 execution:
    Consumes pre-compiled creative decisions from CreativePlan.
    Projects through creative_plan_to_layout_input() compatibility adapter.
    Builds dynamic SubtitleStates through LayoutEngine.
    Composites final output through compose().
- Asset safety:
    Validates required font assets exist in local FONT_REGISTRY before replay.
- Source media identity:
    Validates source SHA-256 for production execution plans (legacy plans retain duration checks).
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Sequence

from magic_hour_subtitles._0_media.ffmpeg import get_video_info
from magic_hour_subtitles._3_creative.creative_plan import (
    CreativePlan,
    validate_creative_plan,
)
from magic_hour_subtitles._3_creative.creative_plan_io import (
    MissingCreativePlanAssetError,
    load_creative_plan,
    resolve_creative_plan_assets,
)
from magic_hour_subtitles._3_creative.planning.creative_plan_compiler import (
    creative_plan_to_layout_input,
)
from magic_hour_subtitles._4_layout.caption_composition import (
    CaptionComposition,
    CaptionCompositionPolicy,
)
from magic_hour_subtitles._4_layout.layout import LayoutEngine, resolve_visual_config
from magic_hour_subtitles.core.models import SubtitleState
from magic_hour_subtitles._4_layout.temporal import trim_post_speech_tails_at_cuts
from magic_hour_subtitles._5_render.compositor import compose
from magic_hour_subtitles.core.contracts import CaptionStyleMode
from magic_hour_subtitles.core.models import (
    Caption,
    CaptionPlan,
    CaptionStyle,
    LayoutConfig,
    StyleConfig,
    Tone,
    VideoInfo,
    Word,
)


def reconstruct_caption_plans_from_creative_plan(
    plan: CreativePlan,
) -> list[CaptionPlan]:
    """Reconstruct Layer 2 CaptionPlans deterministically from CreativeCaption data.

    Speech timing truth, words, spans, treatments, and motion style plans are
    extracted directly from the canonical CreativePlan artifact without speech analysis.
    """
    plans: list[CaptionPlan] = []
    for c in plan.captions:
        words = [
            Word(
                text=w,
                start=ws,
                end=we,
                asr_start=ws,
                asr_end=we,
                aligned_start=ws,
                aligned_end=we,
                alignment_source="wav2vec2-ctc",
            )
            for w, ws, we in zip(c.words, c.word_starts, c.word_ends)
        ]
        cap = Caption(words=words)
        c_plan = CaptionPlan(
            caption=cap,
            tone=Tone.NEUTRAL,
            keyword_indices=c.primary_span,
            style=CaptionStyle(
                font_color="#FFFFFF",
                active_color="#FFFFFF",
                keyword_color="#FFFFFF",
            ),
            primary_span=c.primary_span,
            keyword_spans=getattr(c, "keyword_spans", ()),
            prominence_reasons=getattr(c, "prominence_reasons", ()),
            treatment_plan=c.treatment,
            motion_style_plan=c.motion,
        )
        plans.append(c_plan)
    return plans


def build_states_from_creative_plan(
    plan: CreativePlan,
    video_info: VideoInfo,
    *,
    base_style: StyleConfig | None = None,
    base_layout: LayoutConfig | None = None,
    cut_timestamps: Sequence[float] | None = None,
) -> list[SubtitleState]:
    """Build Layer 4 SubtitleStates directly from a CreativePlan.

    Deterministic replay path:
    1. Validates plan contracts via validate_creative_plan()
    2. Verifies required font assets via resolve_creative_plan_assets()
    3. Reconstructs Layer 2 CaptionPlans from CreativeCaption data
    4. Projects Layer 3 decisions to Layer 4 inputs via creative_plan_to_layout_input()
    5. Resolves display composition policy
    6. Executes LayoutEngine.build_dynamic_states()
    7. Applies post-speech cut trimming if cut_timestamps provided

    Returns:
        List of SubtitleState objects ready for Layer 5 rendering.
    """
    errors = validate_creative_plan(plan)
    if errors:
        raise ValueError(f"CreativePlan failed validation before replay: {'; '.join(errors)}")

    resolve_creative_plan_assets(plan)

    if plan.approved_states is not None:
        from copy import deepcopy
        if video_info != plan.execution_video_info:
            raise ValueError("Execution video metadata mismatch; approved geometry cannot be rescaled")
        if base_style is not None or base_layout is not None or cut_timestamps is not None:
            raise ValueError("Saved execution settings are authoritative; replay overrides are not allowed")
        return list(deepcopy(plan.approved_states))

    caption_plans = reconstruct_caption_plans_from_creative_plan(plan)

    if base_style is None:
        font_sz = plan.typography.font_size if plan.typography and plan.typography.font_size else 42
        base_style = StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC, speech_anchored_reveal=True, font_size=font_sz)
    if base_layout is None:
        base_layout = LayoutConfig()
    _, base_layout = resolve_visual_config(video_info, base_style, base_layout)

    projected_plans, projected_placements, resolved_style = creative_plan_to_layout_input(
        plan, caption_plans, base_style
    )

    composition_policy: CaptionCompositionPolicy | None = None
    if plan.bible and plan.bible.allowed_compositions:
        comp = plan.bible.allowed_compositions[0]
        if isinstance(comp, str):
            comp = CaptionComposition(comp)
        composition_policy = CaptionCompositionPolicy(comp)
    elif plan.captions and plan.captions[0].treatment and plan.captions[0].treatment.composition:
        comp = plan.captions[0].treatment.composition
        if isinstance(comp, str):
            comp = CaptionComposition(comp)
        composition_policy = CaptionCompositionPolicy(comp)

    engine = LayoutEngine(
        video_info,
        resolved_style,
        base_layout,
        composition_policy=composition_policy,
    )

    if projected_placements:
        states = engine.build_dynamic_states(projected_plans, projected_placements)
    else:
        states = engine.build_dynamic_states(projected_plans)

    if cut_timestamps is None and plan.provenance and plan.provenance.diagnostics:
        cut_timestamps = plan.provenance.diagnostics.get("cut_timestamps")

    if cut_timestamps:
        sorted_cuts = sorted(cut_timestamps)
        states, _ = trim_post_speech_tails_at_cuts(states, projected_plans, sorted_cuts)

    return states


def compose_creative_plan(
    plan: CreativePlan, source_path: Path, output_path: Path,
    video_info: VideoInfo, *, progress_callback=None, compose_fn=None,
) -> Path:
    """Shared production/replay export boundary using the existing compositor."""
    if plan.execution_payload is None or plan.final_fingerprint is None:
        raise ValueError("CreativePlan has not completed Layer 4 approval")
    from magic_hour_subtitles._0_media.identity import media_sha256
    if media_sha256(source_path) != plan.source_sha256:
        raise ValueError("Source video content mismatch for CreativePlan execution (SHA-256)")
    from copy import deepcopy
    compositor = deepcopy(plan.execution_compositor)
    if compositor.get("dense_person_matte"):
        # The one replay exception: behind-the-person templates re-run the person matte
        # (docs/ARCHITECTURE.md). Fail before rendering rather than download.
        from magic_hour_subtitles._1_understanding.person_matte import missing_matte_weights
        backend = compositor.get("person_matte_backend", "yolo")
        missing = missing_matte_weights(backend)
        if missing:
            raise MissingCreativePlanAssetError(
                f"This plan's template re-runs the {backend!r} person matte, which needs local weights "
                f"in assets/models: {', '.join(missing)}")
    states = build_states_from_creative_plan(plan, video_info)
    (compose_fn or compose)(source_video=source_path, output_path=output_path,
                           states=states, video_info=video_info,
                           style=deepcopy(plan.execution_style),
                           progress_callback=progress_callback, **compositor)
    return output_path


def render_from_creative_plan(
    plan: CreativePlan | Path | str,
    source_video: Path | str,
    output_path: Path | str,
    *,
    video_info: VideoInfo | None = None,
    verify_fingerprint: bool = True,
    cut_timestamps: Sequence[float] | None = None,
    progress_callback: Callable[[str, float, float], None] | None = None,
    max_duration_delta: float = 2.0,
) -> Path:
    """Render a captioned video directly from a CreativePlan without re-analyzing media.

    Offline replay execution invariant:
    - NO vision model inference (YOLO, scene segmentation, etc.)
    - NO ASR speech transcription (Whisper, alignment, etc.)
    - NO LLM semantic planning or classification
    - Media access ONLY: decodes video frames for rendering/compositing
    - Uses pre-compiled creative decisions from CreativePlan

    Args:
        plan: CreativePlan object or path to saved creative_plan.json
        source_video: Path to the source media file (for compositing)
        output_path: Path for the final composited video
        video_info: Optional pre-probed VideoInfo; if None, probed via get_video_info
        verify_fingerprint: Verify checksum on load (default True)
        cut_timestamps: Optional scene cut timestamps for hold trimming
        progress_callback: Optional progress reporter
        max_duration_delta: Allowed duration difference between plan and source video (seconds)

    Returns:
        Path to the rendered video.
    """
    if isinstance(plan, (str, Path)):
        loaded_plan = load_creative_plan(plan, verify_fingerprint=verify_fingerprint)
    elif isinstance(plan, CreativePlan):
        loaded_plan = plan
    else:
        raise TypeError(f"Expected CreativePlan, Path, or str; got {type(plan).__name__}")

    source_path = Path(source_video)
    if not source_path.is_file():
        raise FileNotFoundError(f"Source video not found: {source_path}")

    if video_info is None:
        video_info = get_video_info(source_path)

    if loaded_plan.source_sha256 is not None:
        from magic_hour_subtitles._0_media.identity import media_sha256
        if media_sha256(source_path) != loaded_plan.source_sha256:
            raise ValueError("Source video content mismatch for CreativePlan replay (SHA-256)")
    if loaded_plan.approved_states is not None:
        if cut_timestamps is not None:
            raise ValueError("Saved cut decisions are authoritative; replay overrides are not allowed")
        return compose_creative_plan(loaded_plan, source_path, Path(output_path), video_info,
                                     progress_callback=progress_callback)

    # Source Media Identity verification (Section 18)
    dur_delta = abs(video_info.duration - loaded_plan.video_duration)
    if dur_delta > max_duration_delta:
        raise ValueError(
            f"Source video duration mismatch for replay: "
            f"video duration ({video_info.duration:.2f}s) differs from plan duration "
            f"({loaded_plan.video_duration:.2f}s) by {dur_delta:.2f}s "
            f"(max allowed: {max_duration_delta:.2f}s)."
        )

    states = build_states_from_creative_plan(
        loaded_plan,
        video_info,
        cut_timestamps=cut_timestamps,
    )

    font_sz = loaded_plan.typography.font_size if loaded_plan.typography and loaded_plan.typography.font_size else 42
    base_style = StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC, font_size=font_sz)
    _, _, resolved_style = creative_plan_to_layout_input(loaded_plan, [], base_style)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    compose(
        source_video=source_path,
        output_path=out,
        states=states,
        video_info=video_info,
        style=resolved_style,
        progress_callback=progress_callback,
    )

    return out


# Public alias for replay boundary
replay_creative_plan = render_from_creative_plan
