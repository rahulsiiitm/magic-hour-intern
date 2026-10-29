"""Verify occupancy detection through the canonical production pipeline on the Smriti fixture."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")

from magic_hour_subtitles._0_media.ffmpeg import get_video_info
from magic_hour_subtitles._1_understanding.analysis_cache import AnalysisCache, build_analysis_manifest
from magic_hour_subtitles._1_understanding.occupancy import CONFIDENCE_HIGH, OccupancyClass
from magic_hour_subtitles._1_understanding.vision import VisionAnalyzer
from magic_hour_subtitles._4_layout.geometry import BOTTOM_CENTER_SAFE, MIDDLE_CENTER_SAFE
from magic_hour_subtitles._5_render.export import validate_exported_video
from magic_hour_subtitles.core.models import (
    ContentCategory,
    FontRole,
    LayoutConfig,
    PipelineConfig,
    PipelineDiagnostics,
    StyleConfig,
    SubtitleMode,
)
from magic_hour_subtitles.pipeline import run_pipeline
from magic_hour_subtitles.core.contracts import CaptionStyleMode
from magic_hour_subtitles.qa.metrics import (
    exact_forbidden_overlap_count,
    exact_forbidden_overlaps,
    forbidden_overlap_frames,
    occupancy_collision_rate,
)


VIDEO_PATH = Path("assets/inputs/smriti_mandhana_emotions_interview_clip.mp4")
OUTPUT_DIR = Path("outputs/verification/occupancy")
REPORT_PATH = OUTPUT_DIR / "production_occupancy_report.json"


def _config(output: Path, mode: SubtitleMode) -> PipelineConfig:
    return PipelineConfig(
        input_video=VIDEO_PATH,
        output_video=output,
        style=StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC),
        layout=LayoutConfig(),
        subtitle_mode=mode,
        smart_placement=True,
        content_category=ContentCategory.PODCAST_INTERVIEW,
    )


def _run_arm(name: str, mode: SubtitleMode, output: Path, source_info):
    diagnostics: list[PipelineDiagnostics] = []
    config = _config(output, mode)
    manifest = build_analysis_manifest(VIDEO_PATH, source_info, config.vision)
    VisionAnalyzer.clear_memory_cache()
    AnalysisCache().clear(manifest.key)
    started = time.perf_counter()
    run_pipeline(config, diagnostics_callback=diagnostics.append)
    wall_seconds = time.perf_counter() - started
    assert len(diagnostics) == 1, f"{name}: expected exactly one diagnostics record"
    diag = diagnostics[0]
    assert diag.occupancy is not None, f"{name}: occupancy diagnostics missing"
    assert diag.occupancy_track is not None, f"{name}: canonical OccupancyTrack missing"
    assert diag.analysis_bundle is not None, f"{name}: AnalysisBundle missing"
    assert diag.analysis_bundle.occupancy_track is diag.occupancy_track
    assert diag.analysis_cache is not None, f"{name}: cache diagnostics missing"
    assert diag.analysis_bundle.frame_manifest.key == diag.analysis_cache["key"]

    rendered_info = validate_exported_video(output, source_info, require_audio=True)
    track = diag.occupancy_track
    placements = diag.placement_plans
    overlaps = exact_forbidden_overlaps(placements, track, source_info)
    exact_count = exact_forbidden_overlap_count(placements, track, source_info)
    sampled_count = forbidden_overlap_frames(
        placements, track, source_info, sample_interval=0.25, video_path=output
    )
    collision_rate = occupancy_collision_rate(
        placements, track, source_info, sample_interval=0.25, video_path=output
    )

    assert exact_count == len(overlaps)
    assert exact_count == 0, f"{name}: exact forbidden overlaps: {overlaps}"
    assert sampled_count == 0, f"{name}: sampled rendered collisions={sampled_count}"
    assert all(
        not p.placement.name.lower().startswith(("top", "upper"))
        for p in placements
    ), f"{name}: top/upper production anchor emitted"

    modal_regions = [
        region
        for region in track.regions
        if region.cls is OccupancyClass.FORBIDDEN
        and region.confidence >= CONFIDENCE_HIGH
        and region.kind in {"modal", "lower_third", "transient_card"}
    ]
    assert len(modal_regions) >= 2, f"{name}: expected transient modal intervals"

    affected = [index for index, plan in enumerate(placements) if plan.occupancy_affected]
    hard_excluded = sum(
        len(plan.occupancy_hard_excluded_candidates) for plan in placements
    )
    degraded = sum(1 for plan in placements if plan.degraded)
    escapes = [
        (index, plan)
        for index, plan in enumerate(placements)
        if plan.fallback_reason == "normal_mode_forbidden_escape"
    ]

    result = {
        "mode": mode.value,
        "output": str(output),
        "output_bytes": output.stat().st_size,
        "dimensions": [rendered_info.width, rendered_info.height],
        "duration_seconds": rendered_info.duration,
        "audio_preserved": True,
        "wall_seconds": round(wall_seconds, 3),
        "pipeline_seconds": round(diag.processing_seconds, 3),
        "vision_analysis_seconds": diag.occupancy["vision_analysis_seconds"],
        "occupancy_detection_seconds": diag.occupancy["occupancy_detection_seconds"],
        "vision_cache_hit": diag.occupancy["vision_cache_hit"],
        "analysis_bundle_schema": diag.analysis_bundle.schema_version,
        "analysis_bundle_frame_count": len(diag.analysis_bundle.frame_analysis),
        "occupancy_regions": diag.occupancy["regions"],
        "modal_intervals": [
            [round(region.t_start, 3), round(region.t_end, 3)]
            for region in modal_regions
        ],
        "affected_caption_indices": affected,
        "affected_caption_count": len(affected),
        "hard_excluded_candidate_count": hard_excluded,
        "degraded_fallback_count": degraded,
        "normal_mode_escape_count": len(escapes),
        "exact_forbidden_overlap_count": exact_count,
        "exact_overlap_records": [asdict(overlap) for overlap in overlaps],
        "occupancy_collision_rate": collision_rate,
        "decoded_renderqa_forbidden_overlap_frames_250ms": sampled_count,
        "anchors": [plan.placement.name for plan in placements],
    }

    assert diag.occupancy["affected_caption_count"] == len(affected)
    assert diag.occupancy["hard_excluded_candidate_count"] == hard_excluded
    assert diag.occupancy["degraded_fallback_count"] == degraded
    assert diag.occupancy["normal_mode_escape_count"] == len(escapes)
    return diag, result


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    source_info = get_video_info(VIDEO_PATH)
    print(
        f"Fixture: {VIDEO_PATH} "
        f"({source_info.width}x{source_info.height}, {source_info.duration:.2f}s)"
    )

    creative_output = OUTPUT_DIR / "smriti_creative_podcast_production.mp4"
    creative_diag, creative = _run_arm(
        "CREATIVE Podcast", SubtitleMode.CREATIVE, creative_output, source_info
    )

    normal_output = OUTPUT_DIR / "smriti_normal_production.mp4"
    normal_diag, normal = _run_arm(
        "NORMAL", SubtitleMode.NORMAL, normal_output, source_info
    )

    assert creative_diag.occupancy["forbidden_region_count"] >= 2
    assert normal_diag.occupancy["forbidden_region_count"] >= 2
    assert normal_diag.resolved_style.editorial_word_limit == 0
    assert normal_diag.creative_diagnostics.get("active") is False
    assert all(
        word.font_role is FontRole.PRIMARY
        for state in normal_diag.subtitle_states
        for word in state.rendered_words
    ), "NORMAL: non-body font role rendered"

    for plan in normal_diag.placement_plans:
        if plan.fallback_reason == "normal_mode_forbidden_escape":
            assert plan.placement.name == MIDDLE_CENTER_SAFE
            assert BOTTOM_CENTER_SAFE in plan.occupancy_hard_excluded_candidates
            assert not plan.degraded
        elif plan.degraded:
            assert plan.fallback_reason == "all_candidates_forbidden_degraded"
            assert plan.placement.name in {BOTTOM_CENTER_SAFE, MIDDLE_CENTER_SAFE}
        else:
            assert plan.placement.name == BOTTOM_CENTER_SAFE
    assert all(
        plan.placement.name in {BOTTOM_CENTER_SAFE, MIDDLE_CENTER_SAFE}
        for plan in normal_diag.placement_plans
    )

    report = {
        "schema_version": "production-occupancy-verification.v1",
        "fixture": str(VIDEO_PATH),
        "creative_podcast": creative,
        "normal": normal,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\nComputed production verification")
    print(
        f"{'Mode':<20} {'Exact':>7} {'RenderQA':>9} {'Rate':>10} "
        f"{'Affected':>10} {'Hard excl.':>11} {'Degraded':>9} {'Escapes':>8}"
    )
    for label, row in (("CREATIVE Podcast", creative), ("NORMAL", normal)):
        print(
            f"{label:<20} {row['exact_forbidden_overlap_count']:>7} "
            f"{row['decoded_renderqa_forbidden_overlap_frames_250ms']:>9} "
            f"{row['occupancy_collision_rate']:>9.2%} "
            f"{row['affected_caption_count']:>10} "
            f"{row['hard_excluded_candidate_count']:>11} "
            f"{row['degraded_fallback_count']:>9} "
            f"{row['normal_mode_escape_count']:>8}"
        )
    print(f"\nReport: {REPORT_PATH}")


if __name__ == "__main__":
    main()
