"""Evaluation-only A/B renderer using one captured production V3 state timeline."""
from __future__ import annotations

import argparse
from bisect import bisect_right
import copy
from dataclasses import asdict, replace
import json
from pathlib import Path
import subprocess
import tempfile
import time
from unittest.mock import patch

from faster_whisper.audio import decode_audio
from magic_hour_subtitles.cli import _default_font_path
from magic_hour_subtitles.compositor import _compose_final, _write_concat_file, normalise_timeline
from magic_hour_subtitles.ffmpeg import get_ffmpeg_exe, get_video_info, run_ffmpeg
from magic_hour_subtitles.models import FontRole, LayoutConfig, PipelineConfig, StyleConfig
from magic_hour_subtitles.pipeline import run_pipeline
from magic_hour_subtitles.renderer import SubtitleRenderer
from scripts.evaluate_prosody import select_regions
from scripts.prosody_signal import analyze_prosody


def automatic_v3_config(video, output):
    info=get_video_info(video)
    style=StyleConfig(font_path=_default_font_path(),font_size=0,font_color='#FFFFFF',
                      highlight_color='#FFD700',outline_color='#000000',outline_width=5,
                      shadow_color='#000000',shadow_offset=2,style_v3=True)
    layout=LayoutConfig(mode='karaoke',max_lines=3,words_per_chunk=3,
                        position='bottom-center-safe',margin_x=int(info.width*.10),
                        margin_y=int(info.height*.05))
    return PipelineConfig(input_video=video,output_video=output,style=style,layout=layout,
                          dynamic_captions=True,style_v3=True,auto_classify_content=True,
                          whisper_model='small.en',whisper_device='cpu',
                          whisper_compute_type='int8', ai_creative=False)


def capture_baseline(video, output):
    """Run normal production once and retain its exact compose inputs."""
    import magic_hour_subtitles.compositor as compositor
    captured={}; diagnostics=[]; original=compositor.compose
    def recording_compose(**kwargs):
        captured.update(source_video=kwargs['source_video'],states=copy.deepcopy(kwargs['states']),
                        video_info=kwargs['video_info'],style=copy.deepcopy(kwargs['style']))
        return original(**kwargs)
    with patch('magic_hour_subtitles.pipeline.compose',side_effect=recording_compose):
        started=time.perf_counter()
        run_pipeline(automatic_v3_config(video,output),diagnostics_callback=diagnostics.append)
        elapsed=time.perf_counter()-started
    if len(diagnostics)!=1 or not captured:
        raise RuntimeError('Production baseline did not expose one completed diagnostic/state set')
    return captured,diagnostics[0],elapsed


def exact_prosody(video, diagnostics):
    from magic_hour_subtitles.forced_alignment import _audio_time_offset
    captions=[]
    for plan in diagnostics.caption_plans:
        hero=(plan.caption.words[plan.v3_hero_index].text
              if plan.v3_hero_index is not None else None)
        captions.append(dict(start=plan.caption.start,end=plan.caption.end,
                             text=plan.caption.text,word_count=len(plan.caption.words),
                             hero_word=hero))
    words=[dict(text=w.text,start=w.start,end=w.end) for w in diagnostics.words]
    started=time.perf_counter(); audio=decode_audio(str(video),sampling_rate=16000)
    decoded=time.perf_counter()
    report=analyze_prosody(audio,captions,words,
                           audio_offset=_audio_time_offset(video))
    report['render_timeline_audio_decode_seconds']=decoded-started
    report['render_timeline_analysis_seconds']=time.perf_counter()-decoded
    return report


def _state_plan_indices(states, rows):
    starts=[r['start'] for r in rows]
    return [max(0,min(len(rows)-1,bisect_right(starts,state.start+1e-7)-1))
            for state in states]


def resolve_variant(states, rows, *, pitch):
    """Warp micro-state duration inside fixed word intervals and scale existing heroes."""
    result=copy.deepcopy(states); plan_indices=_state_plan_indices(result,rows)
    previews=[row['motion_preview_with_pitch' if pitch else 'motion_preview_no_pitch'] for row in rows]
    state_styles=[]
    for state,plan_index in zip(result,plan_indices):
        factors=previews[plan_index]['factors']; has_hero=previews[plan_index]['semantic_hero'] is not None
        state.rendered_words=[replace(word,scale=word.scale*factors['hero_scale'])
                              if has_hero and word.font_role is FontRole.HIGHLIGHT else word
                              for word in state.rendered_words]
        state_styles.append(factors['glow'] if has_hero else 1.)
    groups=[]; begin=0
    def group_key(index):
        current=next((w for w in result[index].rendered_words if w.is_current),None)
        return plan_indices[index],round(current.raw_start,4) if current else None
    while begin<len(result):
        end=begin+1
        while end<len(result) and group_key(end)==group_key(begin): end+=1
        groups.append((begin,end)); begin=end
    for begin,end in groups:
        group=result[begin:end]; plan_index=plan_indices[begin]
        animated=[]
        for i,state in enumerate(group):
            if state.is_caption_entrance or any(w.opacity<.999 for w in state.rendered_words):
                animated.append(i)
            else: break
        if not animated or len(animated)==len(group): continue
        factors=previews[plan_index]['factors']
        timing=factors['entrance_duration'] if any(s.is_caption_entrance for s in group) else factors['reveal_duration']
        timing/=factors['settle_fraction']
        group_start,group_end=group[0].start,group[-1].end
        old_end=group[animated[-1]].end
        target=min(group_end,max(group_start,(group_start+(old_end-group_start)*timing)))
        old_duration=max(old_end-group_start,1e-9)
        for i in animated:
            state=group[i]
            state.start=group_start+(state.start-group_start)/old_duration*(target-group_start)
            state.end=group_start+(state.end-group_start)/old_duration*(target-group_start)
        group[len(animated)].start=target
    return result,state_styles,plan_indices


def compose_variable(source,output,states,video_info,base_style,glow_factors):
    """Existing renderer, with only highlight-glow alpha varying per state."""
    states=normalise_timeline(states,video_info.duration)
    output=Path(output); output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='prosody_ab_') as temporary, \
         tempfile.TemporaryDirectory(prefix='prosody_stage_',dir=output.parent) as staging:
        temporary=Path(temporary); png=[]; renderers={}
        for i,(state,glow) in enumerate(zip(states,glow_factors)):
            alpha=max(0,min(255,round(base_style.white_glow_highlight_alpha*glow)))
            style=replace(base_style,white_glow_highlight_alpha=alpha)
            renderer=renderers.setdefault(alpha,SubtitleRenderer(video_info,style))
            path=temporary/f'state_{i:05d}.png'; renderer.render_to_file(state,path); png.append(path)
        listing=temporary/'concat.txt'; _write_concat_file(listing,states,png,video_info.duration)
        overlay=temporary/'overlay.mkv'
        run_ffmpeg('-y','-f','concat','-safe','0','-i',str(listing),'-fps_mode','vfr',
                   '-c:v','png','-pix_fmt','rgba',str(overlay))
        staged=Path(staging)/output.name
        _compose_final(Path(source),overlay,staged,temporary,video_info,behind_subject=False,
                       frame_analyses=[],occlusion_decisions=[],mask_dilate=2,mask_blur=5,
                       opening_fade_seconds=max(0,base_style.opening_fade_duration_ms or 0)/1000,
                       render_fps=max(30,round(video_info.fps)))
        staged.replace(output)


def comparison(inputs,output):
    exe=get_ffmpeg_exe(); count=len(inputs); labels=['BASELINE','PROSODY','PROSODY + PITCH'][:count]
    filters=[]
    for i,label in enumerate(labels):
        filters.append(f'[{i}:v]drawtext=text={label}:x=24:y=24:fontsize=28:fontcolor=white:borderw=2:bordercolor=black[v{i}]')
    filters.append(''.join(f'[v{i}]' for i in range(count))+f'hstack=inputs={count}[v]')
    started=time.perf_counter()
    subprocess.run([exe,'-hide_banner','-loglevel','error','-y',
                    *sum((['-i',str(p)] for p in inputs),[]),'-filter_complex',';'.join(filters),
                    '-map','[v]','-map','0:a?','-c:v','libx264','-preset','veryfast','-crf','20',
                    '-c:a','aac',str(output)],check=True)
    return time.perf_counter()-started


def focus_clips(threeway,output_dir,rows):
    output_dir.mkdir(parents=True,exist_ok=True); groups=select_regions(rows)
    eligible=lambda indices,n:[i for i in indices if rows[i]['confidence']>=.5][:n]
    chosen=sorted(set(eligible(groups['peaks'],5)+eligible(groups['lows'],4)+
                      eligible(groups['rises'],3)+eligible(groups['falls'],3)))
    exe=get_ffmpeg_exe(); started=time.perf_counter()
    for i in chosen:
        row=rows[i]; start=max(0,row['start']-.5); duration=row['end']-row['start']+1
        subprocess.run([exe,'-hide_banner','-loglevel','error','-y','-ss',f'{start:.3f}',
                        '-i',str(threeway),'-t',f'{duration:.3f}','-c','copy',
                        str(output_dir/f'{i:02d}_{row["start"]:.2f}.mp4')],check=True)
    return chosen,time.perf_counter()-started


def invariant_diagnostics(diagnostics,prosody,indices,baseline,no_pitch,pitch):
    rows=[]
    for i,(plan,signal) in enumerate(zip(diagnostics.caption_plans,prosody['segments'])):
        rows.append(dict(index=i,start=plan.caption.start,end=plan.caption.end,
                         transcript=plan.caption.text,semantic_hero=signal['semantic_hero'],
                         confidence=signal['confidence'],relative_energy=signal['smoothed_relative_energy'],
                         energy_rise=signal['smoothed_energy_rise'],contextual_rate=signal['contextual_rate'],
                         relative_rate=signal['smoothed_relative_rate'],pause_before=signal['pause_before'],
                         pause_after=signal['pause_after'],relative_pitch=signal['relative_pitch'],
                         pitch_rise=signal['smoothed_pitch_rise'],pitch_confidence=signal['pitch_confidence'],
                         variant_b=signal['motion_preview_no_pitch']['factors'],
                         variant_c=signal['motion_preview_with_pitch']['factors'],
                         pitch_contribution=signal['motion_preview_with_pitch']['pitch_contribution']))
    caption_boundaries_unchanged=all(
        plan.caption.start==signal['start'] and plan.caption.end==signal['end']
        for plan,signal in zip(diagnostics.caption_plans,prosody['segments']))
    same_layout=all(
        [(w.text,w.x,w.y,w.font_role) for w in source.rendered_words]
        == [(w.text,w.x,w.y,w.font_role) for w in candidate.rendered_words]
        for source,candidate in zip(baseline,no_pitch))
    same_alignment=all(
        [(w.raw_start,w.raw_end,w.aligned_start,w.aligned_end) for w in source.rendered_words]
        == [(w.raw_start,w.raw_end,w.aligned_start,w.aligned_end) for w in candidate.rendered_words]
        for source,candidate in zip(baseline,no_pitch))
    return dict(captions=rows,caption_boundaries_unchanged=caption_boundaries_unchanged,
                state_count_unchanged=len(baseline)==len(no_pitch)==len(pitch),
                timeline_extent_unchanged=(baseline[0].start,baseline[-1].end)==
                    (no_pitch[0].start,no_pitch[-1].end)==(pitch[0].start,pitch[-1].end),
                layout_inputs_unchanged=same_layout,word_alignment_unchanged=same_alignment,
                microstate_timing_changed=any((a.start,a.end)!=(b.start,b.end)
                                              for a,b in zip(baseline,no_pitch)),
                state_count=len(indices),state_plan_indices=indices)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video',type=Path); parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args(argv); args.output_dir.mkdir(parents=True,exist_ok=True)
    baseline=args.output_dir/'baseline.mp4'
    captured,diagnostics,baseline_seconds=capture_baseline(args.video.resolve(),baseline)
    prosody=exact_prosody(args.video.resolve(),diagnostics)
    outputs=[]; render_times={}
    variant_states=[]
    for name,use_pitch in [('prosody_no_pitch',False),('prosody_with_pitch',True)]:
        states,glow,indices=resolve_variant(captured['states'],prosody['segments'],pitch=use_pitch)
        started=time.perf_counter(); path=args.output_dir/f'{name}.mp4'
        compose_variable(captured['source_video'],path,states,captured['video_info'],captured['style'],glow)
        render_times[name]=time.perf_counter()-started; outputs.append(path); variant_states.append(states)
    checkpoint=dict(input_video=str(args.video.resolve()),
                    completed_outputs=[str(baseline.resolve()),*(str(p.resolve()) for p in outputs)],
                    production=dict(category=diagnostics.content_classification.category.value if diagnostics.content_classification else None,
                                    style_profile=diagnostics.typography_selection,
                                    composition=diagnostics.composition_policy,
                                    placement=diagnostics.placement_policy,
                                    renderer=diagnostics.renderer_style_version),
                    runtimes=dict(baseline_render=baseline_seconds,**render_times))
    (args.output_dir/'render_checkpoint.json').write_text(json.dumps(checkpoint,indent=2),encoding='utf-8')
    bp=args.output_dir/'baseline_vs_prosody.mp4'; pp=args.output_dir/'prosody_vs_pitch.mp4'; triple=args.output_dir/'three_way.mp4'
    compare_times=dict(baseline_vs_prosody=comparison([baseline,outputs[0]],bp),
                       prosody_vs_pitch=comparison(outputs,pp),three_way=comparison([baseline,*outputs],triple))
    selected,focus_time=focus_clips(triple,args.output_dir/'focus_clips',prosody['segments'])
    report=dict(schema_version=1,input_video=str(args.video.resolve()),outputs={
        'baseline':str(baseline.resolve()),'prosody_no_pitch':str(outputs[0].resolve()),
        'prosody_with_pitch':str(outputs[1].resolve()),'baseline_vs_prosody':str(bp.resolve()),
        'prosody_vs_pitch':str(pp.resolve()),'three_way':str(triple.resolve()),
        'focus_clips':str((args.output_dir/'focus_clips').resolve())},
        production=dict(category=diagnostics.content_classification.category.value if diagnostics.content_classification else None,
                        style_profile=diagnostics.typography_selection,composition=diagnostics.composition_policy,
                        placement=diagnostics.placement_policy,renderer=diagnostics.renderer_style_version),
        runtimes=dict(baseline_render=baseline_seconds,
                      prosody_audio_decode=prosody.pop('render_timeline_audio_decode_seconds'),
                      prosody_analysis=prosody.pop('render_timeline_analysis_seconds'),
                      **render_times,comparisons=compare_times,focus_clips=focus_time),
        focus_indices=selected,prosody=prosody,
        invariants=invariant_diagnostics(diagnostics,prosody,indices,
                                         captured['states'],*variant_states))
    (args.output_dir/'evaluation.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    (args.output_dir/'README.md').write_text('Left-to-right labels are burned into comparison videos. All variants reuse one captured production state timeline.\n',encoding='utf-8')
    print(json.dumps(dict(outputs=report['outputs'],production=report['production'],runtimes=report['runtimes'],focus_indices=selected),indent=2))


if __name__=='__main__': main()
