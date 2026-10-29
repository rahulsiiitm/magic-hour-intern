"""Deterministic template frame snapshots and optional offline media smoke renders.

Uses dedicated portrait/landscape assets, fixed timed speech, production layout,
plan sealing and replay. This does not evaluate ASR, vision or placement inference.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'pyproject.toml').is_file())
sys.path.insert(0, str(ROOT))

from magic_hour_subtitles._0_media.ffmpeg import get_video_info, run_ffmpeg
from magic_hour_subtitles.core.models import Caption, Word, StyleConfig, LayoutConfig
from magic_hour_subtitles._3_creative.style.template_registry import LAUNCH_TEMPLATE_IDS, resolve_production_template
from magic_hour_subtitles._3_creative.style.caption_style_presets import apply_caption_style_preset
from magic_hour_subtitles._3_creative.style.template_adaptation import apply_template_execution_settings, adapt_template_plans
from magic_hour_subtitles._3_creative.planning.caption_analysis import analyze_captions
from magic_hour_subtitles._3_creative.planning.creative_plan_compiler import compile_creative_plan, creative_plan_to_layout_input, finalize_creative_plan
from magic_hour_subtitles._3_creative.creative_plan_io import save_creative_plan, load_creative_plan
from magic_hour_subtitles._3_creative.creative_plan_replay import build_states_from_creative_plan, render_from_creative_plan
from magic_hour_subtitles._4_layout.layout import LayoutEngine, resolve_visual_config, approve_execution_geometry
from magic_hour_subtitles._5_render.renderer import SubtitleRenderer
from magic_hour_subtitles.core.contracts import CaptionStyleMode


def snapshot(output: Path, render: bool) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    results = {}
    for source_id in ('asus_product_tech', 'tom_holland_social_anxiety_01'):
        source = ROOT / 'assets' / 'inputs' / (source_id + '.mp4')
        clip = output / (source_id + '.mp4')
        if not clip.exists():
            run_ffmpeg('-y','-i',str(source),'-t','3','-c:v','libx264','-preset','ultrafast','-crf','23','-c:a','aac',str(clip))
        video = get_video_info(clip)
        for template_id in (*LAUNCH_TEMPLATE_IDS, 'normal-subtitle'):
            template = resolve_production_template(explicit_template=template_id).template
            captions = [Caption([Word(text, .1+i*.4, .1+(i+1)*.4) for i,text in enumerate('neural network changes everything'.split())])]
            style, layout = resolve_visual_config(video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), LayoutConfig())
            style = apply_caption_style_preset(style, template.preset)
            style, layout = apply_template_execution_settings(style, layout, template, video)
            plans = adapt_template_plans(analyze_captions(captions), template,
                                         style=style, layout=layout, video_info=video)
            normal = template_id == 'normal-subtitle'
            draft = compile_creative_plan(plans,video,style=style,layout=layout,template=template,is_normal_mode=normal,is_creative_engine=not normal)
            plans, _, style = creative_plan_to_layout_input(draft,plans,style)
            states = LayoutEngine(video,style,layout,composition_policy=template.composition).build_dynamic_states(plans)
            states, _ = approve_execution_geometry(states,plans,video,style,layout)
            final = finalize_creative_plan(draft,states=states,plans=plans,style=style,layout=layout,video_info=video,source_video=clip,composition=template.composition)
            plan_path = output / f'{source_id}-{template_id}.creative-plan.json'
            save_creative_plan(final,plan_path)
            loaded = load_creative_plan(plan_path)
            replay = build_states_from_creative_plan(loaded,video)
            assert replay == list(final.approved_states), template_id
            renderer = SubtitleRenderer(video,style)
            hashes = []
            for i,state in enumerate(replay):
                frame = renderer.render(state)
                hashes.append(hashlib.sha256(frame.tobytes()).hexdigest())
                if i == len(replay)//2:
                    frame.save(output / f'{source_id}-{template_id}.png')
            key = f'{source_id}/{template_id}'
            results[key] = dict(frame_sha256=hashes,state_sha256=hashlib.sha256(repr(replay).encode()).hexdigest(),states=len(replay),replay='passed')
            if render:
                exported = render_from_creative_plan(plan_path,clip,output/f'{source_id}-{template_id}-render.mp4',video_info=video)
                exported_info = get_video_info(exported)
                assert (exported_info.width,exported_info.height) == (video.width,video.height)
                assert abs(exported_info.duration-video.duration) < .2
                results[key]['media'] = 'passed'
            print(key, 'OK', flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'benchmarks/generated/template-smoke')
    parser.add_argument('--compare',type=Path)
    parser.add_argument('--render',action='store_true')
    args = parser.parse_args()
    results = snapshot(args.output,args.render)
    if args.compare:
        baseline = json.loads(args.compare.read_text())
        for key,value in results.items():
            assert value['frame_sha256'] == baseline[key]['frame_sha256'], f'Visual regression: {key}'
            assert value['state_sha256'] == baseline[key]['state_sha256'], f'Execution regression: {key}'
    (args.output/'snapshot.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__ == '__main__':
    main()
