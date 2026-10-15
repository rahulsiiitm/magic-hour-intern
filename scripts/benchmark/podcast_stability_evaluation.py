"""Placement-only probes: identical caption geometry and timing in every arm."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
import html
from pathlib import Path

import cv2
import numpy as np

from magic_hour_subtitles._5_render.compositor import compose
from magic_hour_subtitles._0_media.ffmpeg import get_video_info, run_ffmpeg
from magic_hour_subtitles._4_layout.layout import LayoutEngine, resolve_visual_config
from magic_hour_subtitles.core.models import Caption, CaptionPlan, CaptionStyle, FrameAnalysis, LayoutConfig, StyleConfig, Tone, VisionConfig, Word
from magic_hour_subtitles._3_creative.placement.podcast_placement import BOTTOM_CENTER_SAFE, PodcastPlacementPlanner, PodcastStabilityConfig
from magic_hour_subtitles._3_creative.placement.podcast_placement import measure_region_occupancy
from magic_hour_subtitles._1_understanding.vision import derive_upper_person_region
from magic_hour_subtitles._3_creative.style.caption_style_presets import apply_caption_style_preset
from magic_hour_subtitles._1_understanding.vision import VisionAnalyzer
from scripts.benchmark.evaluate_benchmarks import create_comparison_video


def _style_and_layout(video, preset: str):
    """Resolve the canonical style and layout used by this evaluation."""
    style, layout = resolve_visual_config(
        video,
        StyleConfig(
            style_v3=True,
            enable_animation=True,
            perceptual_word_offset_ms=30,
            opening_fade_duration_ms=0,
        ),
        LayoutConfig(position="bottom-center-safe", max_lines=2),
    )
    return apply_caption_style_preset(style, preset), layout


def probe_plans(duration):
    """Deliberately standardized, non-transcript captions; no chunker or model changes."""
    plans = []
    for i, start in enumerate(np.arange(0, duration-.1, 1.5)):
        end = min(float(start)+1.4, duration)
        tokens = ("Placement stability probe" if i % 2 else "Same caption geometry across every comparison").split()
        step = (end-start)/len(tokens)
        plans.append(CaptionPlan(Caption([Word(t, float(start+j*step), float(start+(j+1)*step))
                                          for j, t in enumerate(tokens)]), Tone.NEUTRAL, (),
                                 CaptionStyle("#ffffff", "#ffff00", "#ffffff")))
    return plans


def synthetic_source(directory, name, boxes_by_segment):
    """Deterministic masks and matching visible subjects, independent of detector quality."""
    source = directory / "source.mp4"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 12, (640, 360))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot create synthetic video: {source}")
    analyses = []
    try:
        for index in range(len(boxes_by_segment)*18):
            boxes = boxes_by_segment[index//18]
            frame = np.full((360, 640, 3), 35, np.uint8)
            mask = np.zeros((90, 160), np.uint8)
            for cx, cy, w, h in boxes:
                x0, y0, x1, y1 = cx-w/2, cy-h/2, cx+w/2, cy+h/2
                cv2.rectangle(frame, (int(x0*640), int(y0*360)), (int(x1*640), int(y1*360)), (80, 120, 160), -1)
                mask[max(0,int(y0*90)):min(90,int(y1*90)), max(0,int(x0*160)):min(160,int(x1*160))] = 255
            cv2.putText(frame, name, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, .5, (240,240,240), 1)
            writer.write(frame)
            if index % 6 == 0:
                analyses.append(FrameAnalysis(index/12, index, 160, 90, mask,
                                              np.zeros_like(mask), np.zeros_like(mask),
                                              person_confidence=.9 if boxes else 0))
    finally:
        writer.release()
    return source, analyses


def evaluate(source, analyses, directory, render, config):
    video = get_video_info(source)
    style, layout = _style_and_layout(video, "clean-editorial")
    engine = LayoutEngine(video, style, layout)
    plans = probe_plans(video.duration)
    v1 = PodcastPlacementPlanner(video, layout, stability=config)
    arms = {
        "fixed_bottom": PodcastPlacementPlanner(video, layout, category="baseline"),
        "current": PodcastPlacementPlanner(video, layout),
        "per_caption": PodcastPlacementPlanner(video, layout, cut_locked=False),
        "v1": v1,
    }
    report = dict(source=str(source.resolve()), probe_captions=True, config=asdict(config),
                  note="Upper-person overlap is a face proxy, not face ground truth. Metrics are sampled caption rectangles.",
                  video=asdict(video), arms={})
    for name, planner in arms.items():
        placements, decisions = planner.plan_placements(plans, analyses, engine)
        rows = []
        last_switch_time = plans[0].caption.start if plans else 0.0
        for i, (plan, placed, decision) in enumerate(zip(plans, placements, decisions)):
            sampled = v1.v1_samples(plan, analyses)
            _, metrics = v1.v1_metrics(sampled, engine.measure_dynamic_caption(plan))
            # Measure the actual arm coordinates, including legacy out-of-margin rectangles.
            width, height = engine.measure_dynamic_caption(plan)
            rect = replace(placed.placement, width=width, height=height,
                           x=max(0, min(placed.placement.x, video.width-width)),
                           y=max(0, min(placed.placement.y, video.height-height)))
            body = [measure_region_occupancy(f.person_map, rect, video) for f in sampled]
            head = [measure_region_occupancy(derive_upper_person_region(f.person_map), rect, video) for f in sampled]
            edge = min(rect.x-layout.margin_x, rect.y-layout.margin_y,
                       video.width-layout.margin_x-rect.x-rect.width,
                       video.height-layout.margin_y-rect.y-rect.height)
            changed = i > 0 and decisions[i-1].final_placement != decision.final_placement
            reversal = i > 1 and changed and decisions[i-2].final_placement == decision.final_placement
            previous_safe = i > 0 and not metrics[decisions[i-1].final_placement]["unsafe"]
            flags = []
            if max(head, default=0) > config.head_unsafe_threshold: flags.append("head_proxy_overlap")
            if max(body, default=0) > config.person_unsafe_threshold: flags.append("person_overlap")
            if edge < 0: flags.append("outside_safe_margin")
            if changed and previous_safe: flags.append("switch_from_safe_anchor")
            if reversal: flags.append("anchor_reversal")
            if all(m["unsafe"] for m in metrics.values()): flags.append("no_safe_anchor")
            since_switch = plan.caption.start-last_switch_time
            if changed and since_switch < config.min_hold_seconds: flags.append("rapid_switch")
            if changed:
                last_switch_time = plan.caption.start
            rows.append(dict(index=i, text=plan.caption.text, end=plan.caption.end, **asdict(decision),
                             rectangle=asdict(rect), person_overlap=float(np.median(body)) if body else None,
                             peak_head_proxy=max(head, default=0), edge_clearance_px=edge,
                             switched=changed, reversal=reversal, seconds_since_switch=since_switch, flags=flags))
        report["arms"][name] = dict(
            switches=sum(r["switched"] for r in rows), reversals=sum(r["reversal"] for r in rows),
            rapid_switches=sum("rapid_switch" in r["flags"] for r in rows),
            person_overlap_captions=sum("person_overlap" in r["flags"] for r in rows),
            head_proxy_overlap_captions=sum("head_proxy_overlap" in r["flags"] for r in rows),
            outside_margin_captions=sum("outside_safe_margin" in r["flags"] for r in rows), captions=rows)
        if render and name != "per_caption":
            compose(source, directory/f"{name}.mp4", engine.build_dynamic_states(plans, placements), video, style)
    (directory/"diagnostics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if render:
        for left in ("fixed_bottom", "current"):
            create_comparison_video(directory/f"{left}.mp4", directory/"v1.mp4", directory/f"{left}_vs_v1.mp4",
                                    left_label=left, right_label="Podcast V1 - placement probes")
    # Review every caption midpoint with measured baseline/V1 boxes and failure flags.
    capture = cv2.VideoCapture(str(source))
    tiles = []
    for row in report["arms"]["v1"]["captions"]:
        capture.set(cv2.CAP_PROP_POS_MSEC, (row["timestamp"]+row["end"])*500)
        ok, frame = capture.read()
        if not ok: continue
        for arm, color in (("fixed_bottom", (0,180,255)), ("v1", (0,255,0))):
            rect = report["arms"][arm]["captions"][row["index"]]["rectangle"]
            cv2.rectangle(frame, (rect["x"],rect["y"]), (rect["x"]+rect["width"],rect["y"]+rect["height"]), color, 3)
        frame = cv2.resize(frame, (480,270))
        cv2.putText(frame, f'{row["index"]} {row["timestamp"]:.1f}s {row["selection_reason"]}', (5,20), cv2.FONT_HERSHEY_SIMPLEX,.4,(255,255,255),1)
        tiles.append(frame)
    capture.release()
    if tiles:
        if len(tiles)%2: tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite(str(directory/"review.jpg"), np.vstack([np.hstack(tiles[i:i+2]) for i in range(0,len(tiles),2)]))
    return {arm: {k:v for k,v in data.items() if k != "captions"} for arm,data in report["arms"].items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/podcast_stability_v1"))
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--video", type=Path, action="append", help="Repeat for local clips; defaults to three available podcast/interview clips")
    parser.add_argument("--duration", type=float, default=12)
    parser.add_argument("--min-hold", type=float, default=3)
    parser.add_argument("--improvement", type=float, default=.20)
    args = parser.parse_args()
    if not np.isfinite(args.duration) or args.duration <= 0:
        parser.error("--duration must be a positive finite number")
    config = PodcastStabilityConfig(min_hold_seconds=args.min_hold, improvement_threshold=args.improvement)
    args.output.mkdir(parents=True, exist_ok=True)
    summary = {}
    if args.synthetic:
        scenarios = {
            "centered_wide": [[(.5,.5,.2,.75)]]*8,
            "off_center": [[(.75,.5,.3,.8)]]*8,
            "two_speakers": [[(.18,.5,.2,.75),(.82,.5,.2,.75)]]*8,
            "close_up": [[(.5,.5,.8,.98)]]*8,
            "jitter": [[(x,.5,.18,.75)] for x in (.44,.56)*4],
            "unsafe_move": [[(.75,.5,.3,.8)]]*2+[[ (.25,.5,.3,.8)]]*6,
            "missing": [[(.75,.5,.3,.8)]]*2+[[]]*2+[[ (.75,.5,.3,.8)]]*4,
        }
        for name, boxes in scenarios.items():
            print(f"Evaluating synthetic {name}", flush=True)
            directory = args.output/name
            directory.mkdir(exist_ok=True)
            source, analyses = synthetic_source(directory, name, boxes)
            summary[name] = evaluate(source, analyses, directory, args.render, config)
    else:
        model = Path("yolo11n-seg.pt")
        if not model.is_file():
            raise FileNotFoundError("Local yolo11n-seg.pt required; evaluation does not download models")
        paths = args.video or [Path("outputs/podcast_placement_v1/source.mp4"),
                              Path("benchmarks/inputs/genre_expansion/podcast_single_speaker_01.webm"),
                              Path("outputs/day8/tom/source.mp4")]
        for i, path in enumerate(paths):
            print(f"Evaluating {path}", flush=True)
            if not path.is_file(): raise FileNotFoundError(path)
            directory = args.output/f"clip_{i}_{path.parent.name}_{path.stem}"
            directory.mkdir(exist_ok=True)
            source = directory/"source.mp4"
            run_ffmpeg("-y", "-i", str(path), "-t", str(args.duration), "-c:v", "libx264", "-preset", "veryfast", "-c:a", "aac", str(source))
            video = get_video_info(source)
            analyses = VisionAnalyzer(VisionConfig(model_name=str(model.resolve()), analysis_fps=2)).analyze(source, video)
            summary[directory.name] = evaluate(source, analyses, directory, args.render, config)
    (args.output/"summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    rows = []
    for name, arms in summary.items():
        rows.append(f'<h2>{html.escape(name)}</h2><a href="{name}/diagnostics.json">Decision diagnostics</a>'
                    f' | <a href="{name}/review.jpg">Review sheet: green V1, yellow fixed bottom</a>')
        rows.append('<table><tr><th>Mode</th><th>Switches</th><th>Reversals</th><th>Person overlap captions</th><th>Head proxy overlap captions</th></tr>')
        for arm, data in arms.items():
            rows.append(f'<tr><td>{arm}</td><td>{data["switches"]}</td><td>{data["reversals"]}</td>'
                        f'<td>{data["person_overlap_captions"]}</td><td>{data["head_proxy_overlap_captions"]}</td></tr>')
        rows.append('</table>')
        if args.render:
            for left in ("fixed_bottom", "current"):
                rows.append(f'<p>{left} versus V1</p><video controls preload="none" width="960" src="{name}/{left}_vs_v1.mp4"></video>')
    (args.output/"index.html").write_text('<!doctype html><meta charset="utf-8"><title>Podcast placement evaluation</title>'
        '<style>body{font:16px system-ui;margin:32px;background:#141821;color:#eee}td,th{padding:8px;text-align:left}a{color:#85bcff}video{max-width:100%}</style>'
        '<h1>Podcast Placement V1</h1><p>Standardized placement probes, not speech-aligned subtitles. '
        'Overlap metrics use sampled masks and full caption rectangles; upper-person masks are not face ground truth.</p>'
        + ''.join(rows), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
