"""Evaluation only: frozen production caption plans, unchanged Podcast V1 policy."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import html
import hashlib
import json
from pathlib import Path
import shutil

import cv2
import numpy as np

from magic_hour_subtitles._4_layout.caption_composition import CaptionComposition, CaptionCompositionPolicy
from magic_hour_subtitles._5_render.compositor import compose, normalise_timeline
from magic_hour_subtitles._4_layout.layout import LayoutEngine
from magic_hour_subtitles.core.models import Placement, VisionConfig
from magic_hour_subtitles._3_creative.placement.podcast_placement import (
    BOTTOM_CENTER_SAFE, PodcastPlacementPlanner, PodcastStabilityConfig, measure_region_occupancy,
    trim_post_speech_tails_at_cuts,
)
from magic_hour_subtitles._1_understanding.vision import derive_upper_person_region
from magic_hour_subtitles._5_render.renderer import SubtitleRenderer
from magic_hour_subtitles._1_understanding.vision import VisionAnalyzer
from scripts.benchmark.evaluate_benchmarks import create_comparison_video
from scripts.benchmark.evaluate_caption_candidates import prepare, fingerprint
from scripts.benchmark.podcast_stability_evaluation import probe_plans

SAMPLES = {
    "interview": dict(video="benchmarks/inputs/genre_expansion/podcast_interview_01.webm", start=35, duration=25,
                      cache="outputs/podcast_placement_v1", probe="clip_0_podcast_placement_v1_source"),
    "single_mixed": dict(video="benchmarks/inputs/genre_expansion/podcast_single_speaker_01.webm", start=0, duration=30,
                         probe="clip_1_genre_expansion_podcast_single_speaker_01"),
    "tom": dict(video="assets/inputs/tom_holland_social_anxiety_01.mp4", start=0, duration=12,
                cache="outputs/day8/tom", probe="clip_2_tom_source"),
}


def anchor_metrics(rows, tail_trims=None):
    switches = sum(r["switched"] for r in rows)
    holds = []
    run_start = rows[0]["visible_start"] if rows else 0.0
    for r in rows[1:]:
        if r["switched"]:
            holds.append(r["start"]-run_start)
            run_start = r["start"]
    if rows:
        holds.append(rows[-1]["visible_end"]-run_start)
    return dict(captions=len(rows),
                switches=switches,
                reversals=sum(r["reversal"] for r in rows),
                anchor_hold_seconds=holds,
                average_anchor_hold_seconds=float(np.mean(holds)) if holds else 0.0,
                average_visible_hold_duration=float(np.mean([r["visible_end"] - r["visible_start"] for r in rows])) if rows else 0.0,
                # Baseline bottom is an explicit control, not a detection fallback.
                fallback_count=sum(r["fallback"] for r in rows),
                unsafe_escapes=sum(r["reason"] == "unsafe_escape" for r in rows),
                discretionary_switches=sum(r["reason"] == "meaningful_improvement" for r in rows),
                unclassified_switches=sum(r["switched"] and r["reason"] not in
                                         ("unsafe_escape", "meaningful_improvement", "uncertain_detection", "no_visual_samples", "stale_evidence_fallback") for r in rows),
                person_overlap_flags=sum(any(f["person"] > .15 for f in r["audit_samples"]) for r in rows),
                head_proxy_overlap_flags=sum(any(f["head_proxy"] > .05 for f in r["audit_samples"]) for r in rows),
                no_visible_audit_samples=sum(not r["audit_samples"] for r in rows),
                short_caption_switches=sum("short_caption_switch" in r["heuristics"] for r in rows),
                repeated_speech_beat_switches=sum("repeated_speech_beat_switch" in r["heuristics"] for r in rows),
                caption_spans_detected_cut=sum(bool(r["speech_cut_times"]) for r in rows),
                visible_span_crosses_detected_cut=sum(bool(r["visible_cut_times"]) for r in rows),
                framing_change_heuristic=sum(bool(r["composition_change_times"]) for r in rows),
                hold_blocked_clear_improvement=sum("hold_blocked_clear_improvement" in r["heuristics"] for r in rows),
                became_unsafe_during_long_hold=sum("became_unsafe_during_long_hold" in r["heuristics"] for r in rows),
                became_unsafe_during_visible_hold=sum(bool(r["audit_samples"] and not r["audit_samples"][0]["unsafe"] and any(s["unsafe"] for s in r["audit_samples"][1:])) for r in rows),
                uncertain_fallback_moves=sum(r["switched"] and r["reason"] in
                                             ("uncertain_detection", "no_visual_samples", "stale_evidence_fallback") for r in rows),
                zero_sample_recovery_count=sum(bool(r["decision"].get("zero_sample_recovered")) for r in rows),
                retained_during_uncertainty_count=sum(bool(r["decision"].get("retained_during_uncertainty")) for r in rows),
                stale_evidence_fallback_count=sum(bool(r["decision"].get("stale_evidence_fallback")) for r in rows),
                post_speech_tails_clipped_at_cuts=len(tail_trims or []))


def temporal_flags(row, previous, before_previous):
    """Inspection heuristics, not additional policy rules or human severity labels."""
    flags = []
    if row["switched"] and previous and min(row["speech_duration"],previous["speech_duration"]) < .75:
        flags.append("short_caption_switch")
    if row["switched"] and previous and previous["switched"] and before_previous:
        if row["start"]-before_previous["start"] < 3:
            flags.append("repeated_speech_beat_switch")
    if row["reason"] == "minimum_hold" and row["decision"]["score_improvement"] >= .20:
        flags.append("hold_blocked_clear_improvement")
    samples = row["audit_samples"]
    if row["visible_end"]-row["visible_start"] >= 3 and samples and not samples[0]["unsafe"]:
        if any(f["unsafe"] for f in samples[1:]):
            flags.append("became_unsafe_during_long_hold")
    if any(s["unsafe"] and s["time"] >= row["end"] for s in samples):
        flags.append("unsafe_after_speech_end")
    if row["speech_cut_times"]: flags.append("caption_spans_detected_cut")
    if row["visible_cut_times"]: flags.append("visible_span_crosses_detected_cut")
    if row["composition_change_times"]: flags.append("composition_change")
    return flags


def group_states(plans, states):
    owners = {(w.start,w.end):i for i,p in enumerate(plans) for w in p.caption.words}
    grouped = [[] for _ in plans]
    for state in states:
        indices = {owners[(w.raw_start,w.raw_end)] for w in state.rendered_words}
        if not indices: continue
        if len(indices) != 1: raise ValueError("Rendered state contains multiple captions")
        if any(w.opacity > 0 for w in state.rendered_words): grouped[indices.pop()].append(state)
    return grouped


def nonposition_signature(states):
    """Verify changing placement does not change timing, typography, emphasis or animation."""
    result = []
    for state in states:
        data = asdict(state)
        for word in data["rendered_words"]:
            word.pop("x")
            word.pop("y")
        result.append(data)
    return result


class ProbeGeometry:
    """Counterfactual only: preserve real plans/time/history, substitute probe dimensions."""
    def __init__(self, engine, target=None):
        self.engine, self.target = engine, target
        self.sizes = [engine.measure_dynamic_caption(p) for p in probe_plans(3)]

    def measure_dynamic_caption(self, plan):
        if self.target is not None and plan is not self.target:
            return self.engine.measure_dynamic_caption(plan)
        return self.sizes[int(plan.caption.start/1.5) % 2]


def audit_clip(source, diagnostic, directory, planner_frames, audit_frames, render, sample):
    video, style, layout = diagnostic.video_info, diagnostic.resolved_style, diagnostic.resolved_layout
    kwargs = {}
    if diagnostic.composition_policy:
        kwargs["composition_policy"] = CaptionCompositionPolicy(CaptionComposition(diagnostic.composition_policy))
    engine = LayoutEngine(video,style,layout,**kwargs)
    plans = list(diagnostic.caption_plans)
    frozen_plans = json.dumps([asdict(p) for p in plans],sort_keys=True,default=str)
    reference = normalise_timeline(engine.build_dynamic_states(plans),video.duration)
    signature = nonposition_signature(reference)
    config = PodcastStabilityConfig()
    v1 = PodcastPlacementPlanner(video,layout,stability=config)
    _, counterfactual = v1.plan_placements(plans,planner_frames,ProbeGeometry(engine))
    local_counterfactual = [v1.plan_placements(plans[:i+1],planner_frames,ProbeGeometry(engine,p))[1][-1]
                            for i,p in enumerate(plans)]
    probe_path = Path("outputs/podcast_stability_v1")/sample["probe"]/"diagnostics.json"
    old_probe = json.loads(probe_path.read_text())["arms"]["v1"]["captions"] if probe_path.exists() else []
    cuts = sorted({f.timestamp for f in audit_frames if f.scene_cut})
    compositions = [(f.timestamp,v1._resolve_shot_composition([f],(1,1))[1]) for f in audit_frames]
    # Require the new non-uncertain composition in two consecutive dense samples.
    changes = []
    previous_composition = None
    for i,(t,c) in enumerate(compositions[:-1]):
        if "uncertain" in c or compositions[i+1][1] != c: continue
        if previous_composition is not None and c != previous_composition: changes.append(t)
        previous_composition = c
    report = dict(sample=sample, video=asdict(video), source=str(source.resolve()),
                  policy_sha256=fingerprint(Path("magic_hour_subtitles/_3_creative/placement/podcast_placement.py")),
                  config=asdict(config), resolved_style=asdict(style),resolved_layout=asdict(layout),
                  composition=diagnostic.composition_policy, plans_sha256=hashlib.sha256(frozen_plans.encode()).hexdigest(),
                  plans=[asdict(p) for p in plans], planner_fps=2,audit_fps=6,
                  detected_cut_times=cuts, composition_change_heuristic_times=changes, arms={})
    renderer = SubtitleRenderer(video,style)
    head_maps = {f.frame_index:derive_upper_person_region(f.person_map) for f in audit_frames}
    v1_1_config = PodcastStabilityConfig(enable_v1_1=True, clip_tails_at_cuts=True)
    v1_1 = PodcastPlacementPlanner(video, layout, stability=v1_1_config)
    arms = dict(fixed_bottom=PodcastPlacementPlanner(video,layout,category="baseline"),
                previous=PodcastPlacementPlanner(video,layout),v1=v1,v1_1=v1_1)
    all_states = {}
    for name,planner in arms.items():
        print(f"  Auditing {name}: {len(plans)} real captions",flush=True)
        placements, decisions = planner.plan_placements(plans,planner_frames,engine)
        states = normalise_timeline(engine.build_dynamic_states(plans,placements),video.duration)
        assert nonposition_signature(states) == signature, "Placement changed non-position rendering state"
        tail_trims = []
        if name == "v1_1" and getattr(planner.stability, "clip_tails_at_cuts", False):
            states, tail_trims = trim_post_speech_tails_at_cuts(states, plans, cuts)
            states = normalise_timeline(states, video.duration)
        all_states[name] = states
        grouped = group_states(plans,states)
        rows = []
        for i,(plan,placed,decision,own) in enumerate(zip(plans,placements,decisions,grouped)):
            width,height = engine.measure_dynamic_caption(plan)
            selected_frames = v1.v1_samples(plan,planner_frames)
            probe_size = ProbeGeometry(engine).measure_dynamic_caption(plan)
            _,probe_metrics = v1.v1_metrics(selected_frames,probe_size)
            _,actual_metrics = v1.v1_metrics(selected_frames,(width,height))
            rect = replace(placed.placement,width=width,height=height,
                           x=max(0,min(placed.placement.x,video.width-width)),y=max(0,min(placed.placement.y,video.height-height)))
            bounds = [(s,renderer.render(s).getbbox()) for s in own]
            visible = [(s,b) for s,b in bounds if b is not None]
            union = ([min(b[0] for s,b in visible),min(b[1] for s,b in visible),
                      max(b[2] for s,b in visible),max(b[3] for s,b in visible)] if visible else None)
            vstart = min((s.start for s,b in visible),default=plan.caption.start)
            vend = max((s.end for s,b in visible),default=plan.caption.end)
            samples = []
            for frame in audit_frames:
                active = next(((s,b) for s,b in visible if s.start <= frame.timestamp < s.end),None)
                if active is None: continue
                _,bbox = active
                person = measure_region_occupancy(frame.person_map,rect,video)
                head = measure_region_occupancy(head_maps[frame.frame_index],rect,video)
                ink = Placement(rect.name,bbox[0],bbox[1],bbox[2]-bbox[0],bbox[3]-bbox[1])
                samples.append(dict(time=frame.timestamp,person=person,head_proxy=head,
                                    raster_bbox=list(bbox),raster_bbox_person=measure_region_occupancy(frame.person_map,ink,video),
                                    unsafe=person>config.person_unsafe_threshold or head>config.head_unsafe_threshold,
                                    detection_confidence=frame.person_confidence))
            old = next((r for r in old_probe if r["timestamp"] <= plan.caption.start < r["end"]),None)
            switched = i>0 and decision.final_placement != rows[-1]["anchor"]
            row = dict(index=i,text=plan.caption.text,start=plan.caption.start,end=plan.caption.end,
                       speech_duration=plan.caption.end-plan.caption.start,visible_start=vstart,visible_end=vend,
                       visible_intervals=[[s.start,s.end] for s,b in visible],width=width,height=height,
                       raster_union=union, rendered_width=union[2]-union[0] if union else 0,
                       rendered_height=union[3]-union[1] if union else 0,
                       lines=engine.dynamic_line_count(plan),anchor=decision.final_placement,rectangle=asdict(rect),
                       decision=asdict(decision),reason=decision.selection_reason or decision.fallback_reason or "legacy_selection",
                       planner_sample_times=[f.timestamp for f in selected_frames],
                       planner_sample_confidences=[f.person_confidence for f in selected_frames],
                       switched=switched,reversal=bool(i>1 and switched and rows[-2]["anchor"]==decision.final_placement),
                       fallback=name!="fixed_bottom" and decision.final_placement==BOTTOM_CENTER_SAFE,
                       speech_cut_times=[t for t in cuts if plan.caption.start<t<plan.caption.end],
                       visible_cut_times=[t for t in cuts if vstart<t<vend],
                       composition_change_times=[t for t in changes if vstart<t<vend],audit_samples=samples,
                       probe_geometry_anchor=counterfactual[i].final_placement,
                       local_probe_geometry_anchor=local_counterfactual[i].final_placement,
                       local_geometry_decision_changed=decision.final_placement!=local_counterfactual[i].final_placement if name=="v1" else None,
                       geometry_safety_changed_at_selected_anchor=actual_metrics[decision.final_placement]["unsafe"]!=probe_metrics[decision.final_placement]["unsafe"],
                       same_anchor_geometry_comparison=dict(real=actual_metrics[decision.final_placement],probe=probe_metrics[decision.final_placement],probe_size=probe_size),
                       geometry_decision_changed=decision.final_placement!=counterfactual[i].final_placement if name=="v1" else None,
                       original_probe_anchor=old["final_placement"] if old else None)
            row["heuristics"] = temporal_flags(row,rows[-1] if rows else None,rows[-2] if len(rows)>1 else None)
            rows.append(row)
        report["arms"][name] = dict(metrics=anchor_metrics(rows, tail_trims=tail_trims),captions=rows,tail_trims=tail_trims)
        if name == "v1":
            report["arms"][name]["metrics"].update(
                geometry_decision_changes=sum(r["geometry_decision_changed"] for r in rows),
                local_geometry_decision_changes=sum(r["local_geometry_decision_changed"] for r in rows),
                geometry_safety_changes=sum(r["geometry_safety_changed_at_selected_anchor"] for r in rows),
                original_probe_matched_captions=sum(r["original_probe_anchor"] is not None for r in rows),
                original_probe_anchor_differences=sum(r["original_probe_anchor"] is not None and r["original_probe_anchor"]!=r["anchor"] for r in rows))
        if name == "previous":
            # The legacy planner does not instrument these two V1 reason codes.
            report["arms"][name]["metrics"].update(unsafe_escapes=None,discretionary_switches=None)
    assert frozen_plans == json.dumps([asdict(p) for p in plans],sort_keys=True,default=str)
    report["invariants"] = dict(plans_unchanged=True,nonposition_states_identical=True,
                                 real_geometry_counterfactual_changes=sum(r["geometry_decision_changed"] for r in report["arms"]["v1"]["captions"]))
    (directory/"diagnostics.json").write_text(json.dumps(report,indent=2,default=str),encoding="utf-8")
    # Evidence images use rendered subtitles at the actual flagged sampled time.
    capture = cv2.VideoCapture(str(source))
    for arm_name in ("v1", "v1_1"):
        if arm_name not in report["arms"]: continue
        for row in report["arms"][arm_name]["captions"]:
            unsafe = [s["time"] for s in row["audit_samples"] if s["unsafe"]]
            times = sorted(set(unsafe[:1]+row["visible_cut_times"][:1]))
            if not times and (row["heuristics"] or row.get("geometry_decision_changed") or row["switched"]):
                times = [row["audit_samples"][0]["time"]] if row["audit_samples"] else []
            row["screenshots"] = []
            for t in times[:2]:
                capture.set(cv2.CAP_PROP_POS_MSEC,t*1000)
                ok,frame = capture.read()
                if not ok: continue
                state = next((s for s in all_states[arm_name] if s.start<=t<s.end),None)
                if state is not None:
                    overlay = np.asarray(renderer.render(state))
                    alpha = overlay[:,:,3:4]/255
                    frame = (frame*(1-alpha)+overlay[:,:,:3][:,:,::-1]*alpha).astype(np.uint8)
                path = f"{arm_name}_caption_{row['index']:03d}_{t:.3f}.jpg"
                cv2.imwrite(str(directory/path),frame)
                row["screenshots"].append(dict(time=t,path=path))
    capture.release()
    (directory/"diagnostics.json").write_text(json.dumps(report,indent=2,default=str),encoding="utf-8")
    if render:
        for name,states in all_states.items():
            print(f"  Rendering {name}",flush=True)
            compose(source,directory/f"{name}.mp4",states,video,style)
        for left in ("fixed_bottom","previous","v1"):
            create_comparison_video(directory/f"{left}.mp4",directory/"v1_1.mp4",directory/f"{left}_vs_v1_1.mp4",
                                    left_label=left,right_label="V1.1 candidate")
        for left in ("fixed_bottom","previous"):
            create_comparison_video(directory/f"{left}.mp4",directory/"v1.mp4",directory/f"{left}_vs_v1.mp4",
                                    left_label=left,right_label="V1 real captions")
    return report


def write_viewer(root, reports, render):
    all_reports = {}
    for sample_key in SAMPLES:
        if sample_key in reports:
            all_reports[sample_key] = reports[sample_key]
        else:
            diag_file = root / sample_key / "diagnostics.json"
            if diag_file.exists():
                try:
                    all_reports[sample_key] = json.loads(diag_file.read_text(encoding="utf-8"))
                except Exception:
                    pass
    for k, v in reports.items():
        if k not in all_reports:
            all_reports[k] = v

    content = [
        '<!doctype html><meta charset="utf-8"><title>Podcast speech evaluation</title>',
        '<style>',
        'body{font:15px -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;background:#0d1117;color:#c9d1d9;margin:30px;line-height:1.5}',
        'h1,h2,h3{color:#f0f6fc;font-weight:600}',
        'a{color:#58a6ff;text-decoration:none}a:hover{text-decoration:underline}',
        'table{border-collapse:collapse;width:100%;margin:16px 0;font-size:13px;overflow-x:auto;display:block}',
        'th,td{padding:8px 12px;border:1px solid #30363d;text-align:left;white-space:nowrap}',
        'th{background:#161b22;color:#8b949e}',
        'tr:nth-child(even){background:#161b22}',
        'video{width:100%;max-width:1100px;border-radius:6px;border:1px solid #30363d;margin-top:10px;background:#000}',
        'img{max-width:440px;border-radius:6px;border:1px solid #30363d;margin:4px}',
        '.case-card{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:14px;margin:12px 0}',
        '.badge{display:inline-block;padding:2px 8px;border-radius:12px;font-size:11px;font-weight:600;margin-right:4px}',
        '.badge-escape{background:#381c1c;color:#f85149;border:1px solid #da3633}',
        '.badge-hold{background:#2e1f04;color:#d29922;border:1px solid #bb8009}',
        '.badge-cut{background:#1f242c;color:#58a6ff;border:1px solid #388bfd}',
        '</style>',
        '<h1>Real speech-aligned caption placement</h1>',
        '<p>Unchanged V1 thresholds. Same pipeline captions, style and timing in every arm. '
        'Overlap and cuts are detector-derived; temporal flags are inspection heuristics, not human ground truth. '
        'Fallback count means bottom-anchor captions outside the fixed control. Average hold includes silence between same-anchor captions.</p>'
    ]

    keys = [
        ("captions", "Captions"),
        ("switches", "Switches"),
        ("reversals", "Reversals"),
        ("person_overlap_flags", "Person overlap"),
        ("head_proxy_overlap_flags", "Head overlap"),
        ("fallback_count", "Fallback (bottom)"),
        ("unsafe_escapes", "Unsafe escapes"),
        ("discretionary_switches", "Discretionary"),
        ("zero_sample_recovery_count", "Zero-sample recovered"),
        ("retained_during_uncertainty_count", "Retained uncertain"),
        ("stale_evidence_fallback_count", "Stale fallback"),
        ("post_speech_tails_clipped_at_cuts", "Tails clipped at cuts"),
        ("average_anchor_hold_seconds", "Avg anchor hold (s)"),
        ("average_visible_hold_duration", "Avg visible hold (s)"),
        ("caption_spans_detected_cut", "Speech spans cut"),
        ("visible_span_crosses_detected_cut", "Visible crosses cut"),
        ("framing_change_heuristic", "Framing changes"),
        ("became_unsafe_during_long_hold", "Unsafe during long hold"),
        ("became_unsafe_during_visible_hold", "Unsafe in visible hold"),
        ("short_caption_switches", "Short-cap switches"),
        ("uncertain_fallback_moves", "Uncertain fallback moves"),
    ]

    for name, report in all_reports.items():
        content.append(f'<h2>Excerpt: {name}</h2><a href="{name}/diagnostics.json">Full diagnostics and exact caption geometry</a>')
        content.append('<table><thead><tr><th>Mode</th>' + ''.join(f'<th>{label}</th>' for _, label in keys) + '<th>Geom decision changes</th><th>Geom safety changes</th></tr></thead><tbody>')
        for arm, data in report["arms"].items():
            m = data["metrics"]
            row_html = [f'<td><strong>{arm}</strong></td>']
            for k, _ in keys:
                val = m.get(k)
                if val is None:
                    row_html.append('<td>-</td>')
                elif isinstance(val, float):
                    row_html.append(f'<td>{val:.3f}</td>')
                else:
                    row_html.append(f'<td>{val}</td>')
            g_dec = m.get("geometry_decision_changes", "-")
            g_safe = m.get("geometry_safety_changes", "-")
            row_html.append(f'<td>{g_dec}</td>')
            row_html.append(f'<td>{g_safe}</td>')
            content.append('<tr>' + ''.join(row_html) + '</tr>')
        content.append('</tbody></table>')

        clip_dir = root / name
        for left in ("fixed_bottom", "previous", "v1"):
            vid_path = clip_dir / f"{left}_vs_v1_1.mp4"
            if vid_path.exists():
                content.append(f'<h3>{left} versus V1.1</h3><video controls preload="none" src="{name}/{left}_vs_v1_1.mp4"></video>')
        for left in ("fixed_bottom", "previous"):
            vid_path = clip_dir / f"{left}_vs_v1.mp4"
            if vid_path.exists():
                content.append(f'<h3>{left} versus V1</h3><video controls preload="none" src="{name}/{left}_vs_v1.mp4"></video>')

        content.append('<h3>Inspection cases</h3>')
        for row in report["arms"]["v1"]["captions"]:
            if not row.get("screenshots"):
                continue
            heuristics_badges = " ".join(f'<span class="badge badge-cut">{html.escape(h)}</span>' for h in row["heuristics"])
            content.append(
                f'<div class="case-card">'
                f'<p><strong>#{row["index"]}</strong> ({row["start"]:.3f}–{row["end"]:.3f}s, visible {row["visible_start"]:.3f}–{row["visible_end"]:.3f}s) · '
                f'<em>"{html.escape(row["text"])}"</em><br>'
                f'Size: {row["width"]}×{row["height"]}px ({row["lines"]} lines) · Anchor: <code>{row["anchor"]}</code> · '
                f'Reason: <code>{row["reason"]}</code> · Geometry changes decision: {row.get("geometry_decision_changed", False)}<br>'
                f'{heuristics_badges}</p>'
            )
            for shot in row["screenshots"]:
                content.append(f'<a href="{name}/{shot["path"]}"><img loading="lazy" src="{name}/{shot["path"]}" title="{shot["time"]:.3f}s"></a>')
            content.append('</div>')

    (root / "index.html").write_text('\n'.join(content), encoding="utf-8")
    (root / "summary.json").write_text(
        json.dumps({n: {a: d["metrics"] for a, d in r["arms"].items()} for n, r in all_reports.items()}, indent=2),
        encoding="utf-8"
    )



def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path("outputs/podcast_speech_v1"))
    parser.add_argument("--clip",choices=list(SAMPLES),action="append")
    parser.add_argument("--render",action="store_true")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    policy_hash=fingerprint(Path("magic_hour_subtitles/_3_creative/placement/podcast_placement.py"))
    reports={}
    model=Path("yolo11n-seg.pt").resolve()
    if not model.is_file(): raise FileNotFoundError(model)
    for name in args.clip or SAMPLES:
        print(f"Preparing actual pipeline captions: {name}",flush=True)
        directory=args.output/name
        directory.mkdir(exist_ok=True)
        sample=dict(SAMPLES[name],id=name)
        if sample.get("cache") and not (directory/"words.json").exists():
            for file in ("source.mp4","words.json"):
                shutil.copy2(Path(sample["cache"])/file,directory/file)
        source,diagnostic,identity=prepare(sample,directory)
        (directory/"caption_provenance.json").write_text(json.dumps(dict(identity=identity,
            source=str(Path(sample["video"]).resolve()),aligned_word_count=len(diagnostic.words),
            low_confidence_alignment_words=[asdict(w) for w in diagnostic.words if w.alignment_score is not None and w.alignment_score<.1],
            pipeline_helper="scripts.benchmark.evaluate_caption_candidates.prepare",policy_sha256=policy_hash),indent=2))
        print("  Analyzing planner frames (2 fps) and independent hold audit (6 fps)",flush=True)
        frames=VisionAnalyzer(VisionConfig(model_name=str(model),analysis_fps=2)).analyze(source,diagnostic.video_info)
        dense=VisionAnalyzer(VisionConfig(model_name=str(model),analysis_fps=6)).analyze(source,diagnostic.video_info)
        reports[name]=audit_clip(source,diagnostic,directory,frames,dense,args.render,sample)
        write_viewer(args.output,reports,args.render)
    assert policy_hash==fingerprint(Path("magic_hour_subtitles/_3_creative/placement/podcast_placement.py")),"Policy changed during evaluation"
    print(json.dumps({n:{a:d["metrics"] for a,d in r["arms"].items()} for n,r in reports.items()},indent=2))


if __name__=="__main__":
    main()
