"""Podcast placement evaluation entry point.

The CLI runs placement-only multi-clip V1 probes. The original ``run`` function
below remains available to reproduce the previous speech-aligned shot-lock study.

Evaluates an interview/podcast clip with shot variations (single speaker, two-shot)
and compares:
1. PODCAST_PLACEMENT_V1 (per-caption baseline)
2. SHOT_LOCKED_PODCAST_PLACEMENT (cut-locked persistence)
3. side-by-side comparison video
4. detailed before vs after metrics
"""

import json
from collections import Counter
from pathlib import Path

from magic_hour_subtitles._5_render.compositor import compose
from magic_hour_subtitles._0_media.ffmpeg import get_video_info
from magic_hour_subtitles._4_layout.layout import LayoutEngine
from magic_hour_subtitles.core.models import VisionConfig
from magic_hour_subtitles._3_creative.placement.podcast_placement import (
    BOTTOM_CENTER_SAFE,
    CENTER_MIDDLE,
    LEFT_MIDDLE,
    RIGHT_MIDDLE,
    PodcastPlacementPlanner,
)
from magic_hour_subtitles._1_understanding.vision import VisionAnalyzer
from scripts.benchmark.evaluate_benchmarks import create_comparison_video
from scripts.benchmark.podcast_stability_evaluation import _style_and_layout
from scripts.benchmark.evaluate_caption_candidates import prepare


def run():
    root = Path("outputs/podcast_placement_v1")
    root.mkdir(parents=True, exist_ok=True)

    sample = dict(
        id="podcast_interview_01",
        video="benchmarks/inputs/genre_expansion/podcast_interview_01.webm",
        start=35,
        duration=25,
        category="podcast-interview",
        preset="clean-editorial",
    )

    source, diagnostic, _ = prepare(sample, root)
    video = get_video_info(source)
    plans = list(diagnostic.caption_plans)

    base_style, base_layout = _style_and_layout(video, sample["preset"])
    engine = LayoutEngine(video, base_style, base_layout)

    # 1. Run visual analysis on the prepared clip
    print("Running sampled visual analysis on source clip...")
    analyzer = VisionAnalyzer(VisionConfig(model_name="yolo11n-seg.pt", analysis_fps=2.0))
    analyses = analyzer.analyze(source, video)
    print(f"Sampled {len(analyses)} frames across {video.duration:.1f}s.")

    cuts = sorted({round(float(f.timestamp), 3) for f in analyses if getattr(f, "scene_cut", False)})
    print(f"Detected camera cut timestamps: {cuts}")

    # 2. Plan BEFORE: per-caption placement (cut_locked=False)
    planner_before = PodcastPlacementPlanner(video, base_layout, category=sample["category"], cut_locked=False)
    placement_plans_before, decisions_before = planner_before.plan_placements(plans, analyses, engine)

    # 3. Plan AFTER: cut-locked placement (cut_locked=True)
    planner_after = PodcastPlacementPlanner(video, base_layout, category=sample["category"], cut_locked=True)
    placement_plans_after, decisions_after = planner_after.plan_placements(plans, analyses, engine)

    # 4. Metrics computation
    seq_before = [d.final_placement for d in decisions_before]
    seq_after = [d.final_placement for d in decisions_after]

    def analyze_switches(decisions):
        total_switches = 0
        switches_inside_shots = 0
        switches_at_cuts = 0
        for i in range(1, len(decisions)):
            prev = decisions[i - 1]
            curr = decisions[i]
            if curr.final_placement != prev.final_placement:
                total_switches += 1
                # Check if a cut occurred between prev and curr
                at_cut = any(prev.timestamp < c <= curr.timestamp for c in cuts)
                if at_cut:
                    switches_at_cuts += 1
                else:
                    switches_inside_shots += 1
        return total_switches, switches_inside_shots, switches_at_cuts

    total_sw_bef, in_shot_bef, cut_sw_bef = analyze_switches(decisions_before)
    total_sw_aft, in_shot_aft, cut_sw_aft = analyze_switches(decisions_after)

    fallback_count_bef = sum(1 for d in decisions_before if d.final_placement == BOTTOM_CENTER_SAFE)
    fallback_count_aft = sum(1 for d in decisions_after if d.final_placement == BOTTOM_CENTER_SAFE)

    dist_before = dict(Counter(seq_before))
    dist_after = dict(Counter(seq_after))
    for p in (LEFT_MIDDLE, RIGHT_MIDDLE, CENTER_MIDDLE, BOTTOM_CENTER_SAFE):
        dist_before.setdefault(p, 0)
        dist_after.setdefault(p, 0)

    # 5. Write decision JSONs
    def format_rows(decisions):
        return [
            dict(
                index=i,
                text=plan.caption.text,
                timestamp=d.timestamp,
                detected_person_count=d.detected_person_count,
                coarse_person_centers=d.coarse_person_centers,
                center_gap_safe=d.center_gap_safe,
                candidate_placement=d.candidate_placement,
                previous_placement=d.previous_placement,
                final_placement=d.final_placement,
                confidence=d.confidence,
                fallback_reason=d.fallback_reason,
                shot_id=d.shot_id,
            )
            for i, (plan, d) in enumerate(zip(plans, decisions))
        ]

    json_before = root / "decisions_before.json"
    json_before.write_text(json.dumps(dict(
        sample=sample,
        distribution=dist_before,
        switches=dict(total=total_sw_bef, inside_shots=in_shot_bef, at_cuts=cut_sw_bef),
        fallbacks=fallback_count_bef,
        captions=format_rows(decisions_before),
    ), indent=2), encoding="utf-8")

    json_after = root / "decisions_after.json"
    json_after.write_text(json.dumps(dict(
        sample=sample,
        distribution=dist_after,
        switches=dict(total=total_sw_aft, inside_shots=in_shot_aft, at_cuts=cut_sw_aft),
        fallbacks=fallback_count_aft,
        captions=format_rows(decisions_after),
    ), indent=2), encoding="utf-8")
    print(f"Decisions written to {json_before} and {json_after}")

    # 6. Render baseline per-caption video if not present
    video_before = root / "PODCAST_PLACEMENT_V1_per_caption.mp4"
    if not video_before.exists():
        print("Rendering PODCAST_PLACEMENT_V1 per-caption video...")
        states_before = engine.build_dynamic_states(plans, placement_plans_before)
        compose(source, video_before, states_before, video, base_style)
        print(f"Per-caption video written: {video_before}")

    # 7. Render cut-locked placement video
    video_after = root / "SHOT_LOCKED_PODCAST_PLACEMENT.mp4"
    print("Rendering SHOT_LOCKED_PODCAST_PLACEMENT video...")
    states_after = engine.build_dynamic_states(plans, placement_plans_after)
    compose(source, video_after, states_after, video, base_style)
    print(f"Shot-locked video written: {video_after}")

    # 8. Side-by-side comparison video
    comparison_mp4 = root / "comparison_shot_locked.mp4"
    try:
        create_comparison_video(
            video_before,
            video_after,
            comparison_mp4,
            left_label="PODCAST_V1_per_caption",
            right_label="SHOT_LOCKED_PERSISTENCE",
        )
        print(f"Comparison video written: {comparison_mp4}")
    except Exception as exc:
        print(f"[warn] Comparison video skipped: {exc}")

    # 9. Print results summary
    print("\n=== PLACEMENT SEQUENCE ===")
    print("BEFORE (per-caption):")
    print("  " + " -> ".join(seq_before))
    print("AFTER (shot-locked):")
    print("  " + " -> ".join(seq_after))

    print("\n=== SWITCH COUNTS ===")
    print(f"Total switches:          {total_sw_bef} -> {total_sw_aft}")
    print(f"Switches inside shots:   {in_shot_bef} -> {in_shot_aft}")
    print(f"Switches at actual cuts: {cut_sw_bef} -> {cut_sw_aft}")
    print(f"Fallback count:          {fallback_count_bef} -> {fallback_count_aft}")

    print("\n=== DISTRIBUTION ===")
    print(f"BEFORE: {dist_before}")
    print(f"AFTER:  {dist_after}")

    print("\n=== PER-CAPTION COMPARISON ===")
    for i, (p, db, da) in enumerate(zip(plans, decisions_before, decisions_after)):
        changed = " [CHANGED]" if db.final_placement != da.final_placement else ""
        print(f"  [{i:02d}] t={p.caption.start:5.2f}s | BEFORE: {db.final_placement:18s} | AFTER: {da.final_placement:18s}{changed} | '{p.caption.text[:30]}'")


if __name__ == "__main__":
    from scripts.benchmark.podcast_stability_evaluation import main
    main()
