"""Deterministic template frame snapshots and optional offline media smoke renders.

Covers every registry template (manual, CLI-only experiments and the Normal
fallback) on dedicated portrait/landscape assets, with fixed timed speech,
production layout, plan sealing and replay. This does not evaluate ASR, vision
or placement inference: behind-the-person templates plan their cards against a synthetic
centred person, and --render replaces their person matte with that same mock
shape, so lime media checks cover the behind-speaker export path, not matte
quality.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'pyproject.toml').is_file())
sys.path.insert(0, str(ROOT))

from magic_hour_subtitles._0_media.ffmpeg import get_video_info, run_ffmpeg
from magic_hour_subtitles.core.models import Caption, Word, StyleConfig, LayoutConfig, FrameAnalysis
from magic_hour_subtitles._3_creative.style.template_registry import (
    CLI_ONLY_TEMPLATE_IDS, FALLBACK_TEMPLATE_ID, MANUAL_TEMPLATE_IDS, resolve_production_template)
from magic_hour_subtitles._3_creative.style.keyword_card_treatments import plan_keyword_cards
from magic_hour_subtitles._3_creative.style.caption_style_presets import apply_caption_style_preset
from magic_hour_subtitles._3_creative.style.template_adaptation import apply_template_execution_settings, adapt_template_plans
from magic_hour_subtitles._3_creative.planning.caption_analysis import analyze_captions
from magic_hour_subtitles._3_creative.planning.creative_plan_compiler import compile_creative_plan, creative_plan_to_layout_input, finalize_creative_plan
from magic_hour_subtitles._3_creative.creative_plan_io import save_creative_plan, load_creative_plan
from magic_hour_subtitles._3_creative.creative_plan_replay import build_states_from_creative_plan, render_from_creative_plan
from magic_hour_subtitles._4_layout.layout import LayoutEngine, resolve_visual_config, approve_execution_geometry
from magic_hour_subtitles._5_render.renderer import SubtitleRenderer
from magic_hour_subtitles.core.contracts import CaptionStyleMode


TEMPLATE_IDS = (*MANUAL_TEMPLATE_IDS, *CLI_ONLY_TEMPLATE_IDS, FALLBACK_TEMPLATE_ID)


def centred_person(width: int, height: int) -> np.ndarray:
    """Synthetic person: the middle third of the frame from 30% height down."""
    mask = np.zeros((height, width), np.uint8)
    mask[int(height * .3):, width // 3:2 * width // 3] = 255
    return mask


def synthetic_person_analyses(video, step: float = .5) -> list[FrameAnalysis]:
    """Offline frame analyses with a centred person, in place of vision inference."""
    person = centred_person(32, 32 * video.height // video.width)
    return [FrameAnalysis(i * step, round(i * step * video.fps), person.shape[1], person.shape[0],
                          person, None, None, person_confidence=.9)
            for i in range(int(video.duration / step) + 1)]


class MockPersonMatte:
    """Offline stand-in for DensePersonMatte: the synthetic person, no model load."""

    def __init__(self, source_video, *, output_width, output_height, **_):
        self.output_width, self.output_height = output_width, output_height
        self.mask = centred_person(output_width, output_height)

    def scene_cut_between(self, start, end):
        return False

    def mask_at(self, timestamp):
        return self.mask


def snapshot(output: Path, render: bool) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    results = {}
    for source_id in ('asus_product_tech', 'tom_holland_social_anxiety_01'):
        source = ROOT / 'assets' / 'inputs' / (source_id + '.mp4')
        clip = output / (source_id + '.mp4')
        if not clip.exists():
            run_ffmpeg('-y','-i',str(source),'-t','3','-c:v','libx264','-preset','ultrafast','-crf','23','-c:a','aac',str(clip))
        video = get_video_info(clip)
        for template_id in TEMPLATE_IDS:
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
            # As the pipeline (_defers_width_fit): a card template that fits
            # over-wide caption words itself (Overdrive) defers the width check.
            card = template.background_card
            states = LayoutEngine(video,style,layout,composition_policy=template.composition,
                                  deferred_width_fit=bool(card and card.fit_caption_width)).build_dynamic_states(plans)
            compositor = {}
            if template.background_card is not None:
                states, compositor, _ = plan_keyword_cards(states,plans,video,synthetic_person_analyses(video),
                                                             style,template.background_card)
            states, _ = approve_execution_geometry(states,plans,video,style,layout)
            final = finalize_creative_plan(draft,states=states,plans=plans,style=style,layout=layout,video_info=video,source_video=clip,composition=template.composition,
                                           compositor=compositor)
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
                # The mock matte needs no weights, so replay's weights check is skipped too.
                # Caching off: the mock's masks must never be stored as a real matte.
                with mock.patch.dict('os.environ', {'MAGIC_HOUR_CACHE': 'off'}),                      mock.patch('magic_hour_subtitles._1_understanding.person_matte.DensePersonMatte', MockPersonMatte),                      mock.patch('magic_hour_subtitles._1_understanding.person_matte.missing_matte_weights', lambda backend: []):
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
