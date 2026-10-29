"""Compare the actual production route and two selectors on shared evidence.

Run from the repository root. Only the baseline pipeline acquires speech/vision;
the new arms consume its exact objects. Rendering/contact-sheet decoding is
separate from the guarded placement interval. Outputs are intentionally ignored.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
from datetime import date
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch

if __package__ in {None, ''}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from magic_hour_subtitles._0_media.ffmpeg import get_ffmpeg_exe, get_video_info
from magic_hour_subtitles._1_understanding.analysis_bundle import build_analysis_bundle
from magic_hour_subtitles._3_creative.placement.compatibility import measure_legacy_placement
from magic_hour_subtitles._3_creative.placement.constraints import ConstraintEngine
from magic_hour_subtitles._3_creative.placement.engine import PlacementFailure, plan_spatiotemporal
from magic_hour_subtitles._3_creative.placement.intent import resolve_placement_intent
from magic_hour_subtitles._3_creative.placement.scene import build_placement_scenes
from magic_hour_subtitles._3_creative.placement.scoring import FeatureExtractor
from magic_hour_subtitles._4_layout.temporal import trim_post_speech_tails_at_cuts
from magic_hour_subtitles._4_layout.caption_composition import CaptionComposition, CaptionCompositionPolicy
from magic_hour_subtitles._4_layout.layout import LayoutEngine
from magic_hour_subtitles._5_render.compositor import compose
from magic_hour_subtitles._5_render.export import check_has_audio, validate_exported_video
from magic_hour_subtitles.core.models import PipelineConfig, Placement, StyleConfig, LayoutConfig
from magic_hour_subtitles.core.pipeline_support import _enforce_bottom_safe_margin
from magic_hour_subtitles.pipeline import run_pipeline
from magic_hour_subtitles.qa.metrics import exact_forbidden_overlaps
from magic_hour_subtitles.core.contracts import CaptionStyleMode


VIDEOS = {
    'smriti_mandhana_emotions_interview_clip': 'podcast-interview',
    'tom_holland_social_anxiety_01': 'podcast-interview',
    'how_to_speak_better_clip': 'talking-head',
    'psychology_of_discipline_clip': 'talking-head',
    'asus_product_tech': 'product-tech',
    'dying_father_promise_story_clip': 'cinematic-story',
    'breaking_habits_neural_trick_clip': 'talking-head',
    'you_are_not_lazy_motivation_clip': 'talking-head',
}

FAILURE_STATUSES = {'failed', 'failed_gate', 'missing'}


def audio_comparison(source, output):
    """Report decoded audio similarity; the existing exporter encodes AAC."""
    def samples(path):
        result = subprocess.run(
            [get_ffmpeg_exe(), '-v', 'error', '-i', str(path), '-vn', '-ac', '1',
             '-ar', '16000', '-f', 'f32le', '-'], capture_output=True, check=True,
        )
        return np.frombuffer(result.stdout, dtype=np.float32)
    a, b = samples(source), samples(output)
    size = min(len(a), len(b))
    return {
        'source_samples': len(a), 'output_samples': len(b),
        'correlation': float(np.corrcoef(a[:size], b[:size])[0, 1]) if size and np.std(a[:size]) > 0 else None,
    }


def measure_metrics(placements, diagnostic, engine, runtime, records=()):
    scenes = build_placement_scenes(diagnostic.caption_plans, diagnostic.analysis_bundle)
    constraints = ConstraintEngine(engine.layout, experimental_portrait_candidates=True)
    intent = resolve_placement_intent(diagnostic.creative_context)
    extractor = FeatureExtractor()
    visual_plans, boxes, reasons, observations = [], [], Counter(), []
    severities = []
    for index, (placed, scene) in enumerate(zip(placements, scenes)):
        candidate = measure_legacy_placement(
            placed.caption_plan, placed.placement, engine, candidate_id=f'baseline-{index}',
            source='evaluation', geometry_revision='final',
        )
        evaluation = constraints.evaluate(candidate, scene)
        observations.append((scene.display_end - scene.display_start,
                             extractor.extract(candidate, scene, intent, occupancy=evaluation)))
        reasons.update(code for code, _ in evaluation.rejections)
        severities.append(evaluation.occupancy_severity)
        left, top, right, bottom = candidate.visual_bbox
        boxes.append(candidate.visual_bbox)
        visual_plans.append(replace(
            placed, placement=Placement(placed.placement.name, left, top, right-left, bottom-top),
            display_start=scene.display_start, display_end=scene.display_end,
        ))
    collisions = exact_forbidden_overlaps(visual_plans, diagnostic.analysis_bundle.occupancy_track, diagnostic.video_info)
    centers = [((b[0]+b[2])/2/engine.video.width, (b[1]+b[3])/2/engine.video.height) for b in boxes]
    distances = [float(np.hypot(a[0]-b[0], a[1]-b[1])) for a, b in zip(centers, centers[1:])]
    identities = [record['selected_candidate'] for record in records] if records else [p.placement.name for p in placements]
    switches = [i+1 for i in range(len(identities)-1) if identities[i] != identities[i+1]]
    timings = [record['runtime_seconds'] for record in records]
    result = {
        'caption_count': len(placements), 'forbidden_collisions': len(collisions),
        'forbidden_collision_duration': sum(c.overlap_duration for c in collisions),
        'occupancy_severity': severities,
        'out_of_frame': reasons['frame_containment'],
        'top_violations': reasons['prohibited_production_region'],
        'safe_area_violations': reasons['safe_margin_violation'] + reasons['platform_ui_exclusion'],
        'switches': len(switches), 'in_shot_switches': sum(not scenes[i].cut_before for i in switches),
        'cut_switches': sum(scenes[i].cut_before for i in switches),
        'normalized_movement': sum(distances),
        'aba_oscillations': sum(identities[i] == identities[i-2] and identities[i] != identities[i-1] for i in range(2, len(identities))),
        'degraded_count': sum(p.degraded for p in placements),
        'placement_seconds': runtime,
        'segment_p50_seconds': float(np.percentile(timings, 50)) if timings else None,
        'segment_p95_seconds': float(np.percentile(timings, 95)) if timings else None,
        'candidate_count': sum(r['candidate_count'] for r in records) if records else None,
        'rejected_count': sum(r['rejected_count'] for r in records) if records else None,
        'rejection_distribution': dict(Counter(code for r in records for c in r['candidates'] for code, _ in c['rejections'])),
        'no_legal_candidate_count': sum(r['degraded'] for r in records) if records else None,
        'selected_sources': dict(Counter(r['selected_source'] for r in records)),
        'source_overlay_overlap': None,
        'source_overlay_status': 'unavailable unless a registered detector supplies this evidence',
    }
    names = {o.name for _, items in observations for o in items}
    for name in sorted(names):
        values = [(duration, o.value) for duration, items in observations for o in items if o.name == name and o.value is not None]
        result[name + '_peak'] = max((value for _, value in values), default=None)
        total = sum(duration for duration, _ in values)
        result[name + '_duration_weighted'] = sum(duration * value for duration, value in values)/total if total else None
    return result


def contact_sheet(paths, segments, output):
    import cv2
    from PIL import Image, ImageDraw
    chosen = [0, len(segments)//2, max(0, len(segments)-1)] if segments else []
    sheet = Image.new('RGB', (480 * len(paths), 300 * len(chosen)), '#171717')
    draw = ImageDraw.Draw(sheet)
    for column, (label, path) in enumerate(paths.items()):
        capture = cv2.VideoCapture(str(path))
        try:
            for row, index in enumerate(chosen):
                segment = segments[index]
                timestamp = segment['scene']['display_start'] + .15
                capture.set(cv2.CAP_PROP_POS_MSEC, timestamp*1000)
                ok, frame = capture.read()
                if not ok:
                    continue
                image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                image.thumbnail((480, 250))
                sheet.paste(image, (column*480, row*300))
                draw.text((column*480+5, row*300+252), f'{label}  {timestamp:.2f}s', fill='white')
                if label != 'legacy':
                    draw.text((column*480+5, row*300+271), segment['selected_candidate'] + (' DEGRADED' if segment['degraded'] else ''), fill='white')
        finally:
            capture.release()
    if chosen:
        sheet.save(output)


def evaluate_video(stem, output_dir, render_greedy=False):
    source = Path('assets/inputs') / (stem + '.mp4')
    if not source.exists():
        return {'status': 'missing', 'source': str(source)}
    directory = output_dir / stem
    directory.mkdir(parents=True, exist_ok=True)
    config = PipelineConfig(
        source, directory/'legacy.mp4', StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), LayoutConfig(),
        dynamic_captions=True, smart_placement=True, content_category=VIDEOS[stem],
    )
    captured, elapsed = [], []
    # Time the actually routed selector, without replacing its implementation.
    import magic_hour_subtitles.pipeline as pipeline
    def timed(original):
        def call(*args, **kwargs):
            start = perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                elapsed.append(perf_counter()-start)
        return call
    started = perf_counter()
    with ExitStack() as stack:
        for cls, name in [(pipeline.PlacementPlanner, 'plan'), (pipeline.PodcastPlacementPlanner, 'plan_placements')]:
            stack.enter_context(patch.object(cls, name, timed(getattr(cls, name))))
        run_pipeline(config, diagnostics_callback=captured.append)
    diagnostic = captured[0]
    if diagnostic.analysis_bundle is None or not diagnostic.placement_plans:
        raise RuntimeError('Production baseline did not yield shared evidence and placements')
    composition = CaptionCompositionPolicy(CaptionComposition(diagnostic.composition_policy)) if diagnostic.composition_policy else None
    engine = LayoutEngine(diagnostic.video_info, diagnostic.resolved_style, diagnostic.resolved_layout,
                          **({'composition_policy': composition} if composition else {}))
    def finalize(placed):
        return _enforce_bottom_safe_margin([placed], engine, diagnostic.video_info, safe_fraction=.90)[0]
    report = {
        'status': 'complete', 'source': str(source.resolve()),
        'baseline_route': diagnostic.creative_diagnostics['planner_type'],
        'analysis_manifest_key': diagnostic.analysis_bundle.frame_manifest.key,
        'analysis_cache': diagnostic.analysis_cache,
        'baseline_end_to_end_seconds': perf_counter()-started,
        'arms': {'legacy': measure_metrics(diagnostic.placement_plans, diagnostic, engine, sum(elapsed))},
    }
    # Exercise warm persistent replay independently, never once per arm.
    warm_start = perf_counter()
    warm = build_analysis_bundle(source, diagnostic.video_info, config.vision)
    report['warm_analysis_seconds'] = perf_counter()-warm_start
    report['warm_cache'] = warm.cache_diagnostics
    rendered = {'legacy': directory/'legacy.mp4'}
    guards = [
        'cv2.VideoCapture', 'magic_hour_subtitles._1_understanding.vision.VisionAnalyzer.analyze',
        'magic_hour_subtitles._2_speech.transcription.transcribe', 'magic_hour_subtitles._1_understanding.analysis_cache.AnalysisCache.write',
    ]
    segments = []
    for selector in ('greedy', 'temporal'):
        try:
            with ExitStack() as stack:
                for target in guards:
                    stack.enter_context(patch(target, side_effect=AssertionError('placement acquisition: '+target)))
                result = plan_spatiotemporal(diagnostic.caption_plans, diagnostic.analysis_bundle, engine,
                                            context=diagnostic.creative_context, selector=selector, finalize=finalize)
                repeated = plan_spatiotemporal(diagnostic.caption_plans, diagnostic.analysis_bundle, engine,
                                              context=diagnostic.creative_context, selector=selector, finalize=finalize)
                assert result.placement_plans == repeated.placement_plans, 'nondeterministic repeated placement'
        except PlacementFailure as exc:
            report['status'] = 'failed_gate'
            report['arms'][selector] = {'status': 'no_legal_candidate', 'error': str(exc), 'diagnostics': exc.diagnostics}
            print('PLACEMENT GATE', stem, selector, str(exc), flush=True)
            continue
        segments = result.diagnostics['segments']
        report['arms'][selector] = measure_metrics(result.placement_plans, diagnostic, engine,
                                                  result.diagnostics['runtime_seconds'], result.diagnostics['segments'])
        (directory/f'{selector}_diagnostics.json').write_text(json.dumps(result.diagnostics, indent=2, allow_nan=False), encoding='utf-8')
        if selector == 'temporal' or render_greedy:
            states = engine.build_dynamic_states(list(diagnostic.caption_plans), list(result.placement_plans))
            cuts = [frame.timestamp for frame in diagnostic.analysis_bundle.frame_analysis if frame.scene_cut]
            states, _ = trim_post_speech_tails_at_cuts(states, list(diagnostic.caption_plans), cuts)
            path = directory/f'{selector}.mp4'
            compose(source, path, states, diagnostic.video_info, diagnostic.resolved_style)
            rendered[selector] = path
    report['exports'] = {}
    for label, path in rendered.items():
        validate_exported_video(path, diagnostic.video_info, require_audio=check_has_audio(source))
        report['exports'][label] = {'path': str(path.resolve()), 'valid': True, 'audio': audio_comparison(source, path)}
    contact_sheet(rendered, segments, directory/'contact_sheet.jpg')
    report['total_seconds'] = perf_counter()-started
    (directory/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--videos', nargs='+', choices=VIDEOS, default=list(VIDEOS))
    parser.add_argument('--output-dir', type=Path,
                        default=Path('benchmarks/generated') / date.today().isoformat() / 'spatiotemporal-placement')
    parser.add_argument('--render-greedy', action='store_true')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    reports = {}
    for stem in args.videos:
        print('EVALUATING', stem, flush=True)
        try:
            reports[stem] = evaluate_video(stem, args.output_dir, args.render_greedy)
        except Exception as exc:
            # Each failed row stays explicit; independent videos still run.
            reports[stem] = {'status': 'failed', 'error': f'{type(exc).__name__}: {exc}'}
            print('FAILED', stem, reports[stem]['error'], flush=True)
        (args.output_dir/'report.json').write_text(json.dumps(reports, indent=2, allow_nan=False), encoding='utf-8')
    print(args.output_dir.resolve()/'report.json', flush=True)
    return int(any(r.get('status') in FAILURE_STATUSES for r in reports.values()))


if __name__ == '__main__':
    raise SystemExit(main())
