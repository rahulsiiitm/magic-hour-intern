"""Explicit deterministic DesignSystem evaluation; no production category routing.

Example:
  python -m scripts.evaluate_design_system --video assets/inputs/clip.mp4 \
    --system cinematic_kinetic_editorial_v1 --variant motorsport_red --output outputs/day17/clip
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import re
import statistics

import cv2
import numpy as np
from PIL import Image, ImageDraw

from src._0_media.ffmpeg import get_video_info, run_ffmpeg
from src._1_understanding.vision import VisionAnalyzer
from src._2_speech.caption_chunker import chunk_words
from src._2_speech.transcription import transcribe
from src._3_creative.planning.caption_analysis import analyze_captions
from src._3_creative.semantics.phrase_prominence import resolve_phrase_prominence
from src._3_creative.design_systems import resolve_design_system
from src.core.design_system_execution import execute_design_system
from src.core.models import FrameAnalysis, LayoutConfig, VisionConfig, Word
from src._5_render.compositor import compose
from src._5_render.export import validate_exported_video
from src._5_render.renderer import SubtitleRenderer


def tokens(text):
    return re.findall(r"[\w']+", text.lower().replace('\u2019', "'"))


def text_agreement(a, b):
    a,b=Counter(tokens(a)),Counter(tokens(b))
    total=sum(a.values())+sum(b.values())
    return 2*sum((a & b).values())/total if total else 1.


def visual_evidence(source, video, cache, source_hash):
    """Replay measured L1 inputs for deterministic evaluations, without pickle."""
    config=VisionConfig()
    fields=('person_map','clutter_map','motion_map','foreground_map','face_map','product_map')
    if cache.exists():
        with np.load(cache,allow_pickle=False) as data:
            metadata=json.loads(str(data['metadata']))
            if metadata['source_sha256']!=source_hash or metadata['config']!=json.loads(json.dumps(asdict(config))):
                raise ValueError('Vision evidence cache does not match source/configuration')
            frames=[]
            for i,row in enumerate(metadata['frames']):
                maps={name:data[f'{i}_{name}'] if f'{i}_{name}' in data else None for name in fields}
                frames.append(FrameAnalysis(**row,**maps))
            return frames
    frames=VisionAnalyzer(config).analyze(source,video)
    arrays={};rows=[]
    for i,frame in enumerate(frames):
        row={k:v for k,v in vars(frame).items() if k not in fields}
        rows.append(row)
        for name in fields:
            if getattr(frame,name) is not None:
                arrays[f'{i}_{name}']=getattr(frame,name)
    arrays['metadata']=np.array(json.dumps(dict(source_sha256=source_hash,config=asdict(config),frames=rows)))
    np.savez_compressed(cache,**arrays)
    return frames


def compare_annotation(reference, predicted):
    """All annotated states count; missing output cannot improve the denominator.

    Match the greatest temporal overlap, then visible-text agreement. Semantic
    scores use only manually inferred nonempty visual-primary references, not
    empty/empty matches. This is grammar agreement, never pixel equality.
    """
    rows=[]
    for ref in reference['states']:
        overlaps=[(max(0,min(ref['end'],p['end'])-max(ref['start'],p['start'])),p) for p in predicted]
        overlap,p=max(overlaps,key=lambda pair:(pair[0],text_agreement(ref['text'],pair[1]['text'])),default=(0,None))
        if overlap<=0:
            p=None
        ref_primary=ref['semantic_span_information']['primary_text']
        entry=dict(reference_id=ref['id'],reference_text=ref['text'],generated_text=p['text'] if p else None,
            visible_text_agreement=text_agreement(ref['text'],p['text']) if p else 0.,
            composition_agreement=bool(p and ref['composition']==p['composition']),
            placement_agreement=bool(p and ref['placement']==p['placement']),
            progressive_build_agreement=bool(p and ref['continues_previous']==(p['reset_reason'] is None)),
            reset_agreement=bool(p and ref['reset']==(p['reset_reason'] is not None)),
            state_start_difference_ms=abs(ref['start']-p['start'])*1000 if p else None,
            state_end_difference_ms=abs(ref['end']-p['end'])*1000 if p else None,
            density_difference=abs(len(ref['words'])-len(p['visible_words'])) if p else len(ref['words']))
        if p:
            word_roles={}
            for word,idx in zip(tokens(p['text']),p['visible_words']):
                role=next(r for r in p['presentation'] if r['word_index']==idx)
                word_roles[word]=(role['role'],role['accent'])
            entry['scale_role_agreement']=sum(word_roles.get(w,(None,None))[0]==role for w,role in zip(tokens(ref['text']),ref['visual_roles']))/len(ref['words'])
            entry['accent_role_agreement']=sum(word_roles.get(w,(None,None))[1]==(w in tokens(' '.join(ref['accent_words']))) for w in tokens(ref['text']))/len(ref['words'])
            entry['semantic_phrase_agreement']=(text_agreement(' '.join(ref_primary),p['primary_text']) if ref_primary else None)
        else:
            entry.update(scale_role_agreement=0.,accent_role_agreement=0.,semantic_phrase_agreement=0. if ref_primary else None)
        rows.append(entry)
    metrics={}
    for name in ('visible_text_agreement','semantic_phrase_agreement','composition_agreement',
                 'placement_agreement','accent_role_agreement','scale_role_agreement',
                 'progressive_build_agreement','reset_agreement','state_start_difference_ms',
                 'state_end_difference_ms','density_difference'):
        values=[r[name] for r in rows if r[name] is not None]
        metrics[name]=dict(mean=round(statistics.mean(values),4) if values else None, n=len(values))
    cuts=sorted({c for r in reference['states'] for c in r['scene_cut_estimates']})
    continuity=[]
    for cut in cuts:
        before=next((p for p in predicted if p['start']<=cut-.04<p['end']),None)
        after=next((p for p in predicted if p['start']<=cut+.04<p['end']),None)
        continuity.append(dict(cut=cut,preserved=bool(before and after and before['segment_index']==after['segment_index'] and before['base_xy']==after['base_xy'])))
    metrics['continuity_agreement']=dict(mean=statistics.mean(c['preserved'] for c in continuity) if continuity else None,n=len(continuity))
    return dict(metrics=metrics,states=rows,continuity=continuity,
                timing_uncertainty_ms=reference['timing_uncertainty_ms'],
                semantic_reference_is_visual_inference=True)


def evaluate(args):
    source=Path(args.video).resolve()
    prohibited=Path('benchmarks/inputs').resolve()
    if source.is_relative_to(prohibited):
        raise ValueError('Evaluation inputs must use assets/inputs, not benchmarks/inputs')
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    policy=resolve_design_system(args.system,args.variant,evaluation=True)
    video=get_video_info(source)
    source_hash=hashlib.sha256(source.read_bytes()).hexdigest()
    words=([Word(**w) for w in json.loads(Path(args.words).read_text(encoding='utf-8'))] if args.words else
           transcribe(source,model_size='distil-large-v3',device='cuda',compute_type='float16',speech_timing=True))
    words_snapshot=[asdict(w) for w in words]
    (out/'source_words.json').write_text(json.dumps(words_snapshot,indent=2),encoding='utf-8')
    # Existing speech chunker and canonical semantic resolver; never use the
    # annotation to set source words, spans, beat boundaries or compositions.
    plans=resolve_phrase_prominence(analyze_captions(chunk_words(words,portrait=video.height>video.width)),category=args.category)
    plan_snapshot=[asdict(p) for p in plans]
    print(f'Analyzing {source.name}: {len(words)} words, {len(plans)} captions',flush=True)
    analyses=visual_evidence(source,video,out/'vision_evidence.npz',source_hash)
    states,placements,report,style=execute_design_system(plans,policy,video,LayoutConfig(),analyses=analyses)
    again=execute_design_system(plans,policy,video,LayoutConfig(),analyses=analyses)
    assert report==again[2], 'Non-deterministic policy/layout data'
    assert [asdict(p) for p in plans]==plan_snapshot and [asdict(w) for w in words]==words_snapshot
    # Include semantic text in reports without leaking the reference into execution.
    for row in report['states']:
        plan=plans[row['caption_index']]
        row['primary_text']=' '.join(plan.caption.words[i].text for i in plan.primary_span)
    renderer=SubtitleRenderer(video,style)
    hashes=[]
    for state,repeat in zip(states,again[0]):
        image=renderer.render(state)
        digest=hashlib.sha256(image.tobytes()).hexdigest()
        assert digest==hashlib.sha256(renderer.render(repeat).tobytes()).hexdigest()
        hashes.append(digest)
    report.update(source_sha256=source_hash,source=str(source),source_video=asdict(video),
        policy_sha256=hashlib.sha256(policy.to_json().encode()).hexdigest(),
        transcript_unchanged=True,semantics_unchanged=True,timings_unchanged=True,
        deterministic_policy_and_layout=True,deterministic_raster=True,raster_hashes=hashes,
        words=len(words),captions=len(plans),segments=len(placements),
        composition_counts=dict(Counter(r['composition'] for r in report['states'])),
        placement_counts=dict(Counter(p.placement.name for p in placements)),
        short_states=sum(s.end-s.start<.220-1e-6 for s in states),
        longest_state_ms=max((s.end-s.start)*1000 for s in states),
        min_font_size=min((s.visual_style.font_size for s in states),default=0),
        cadence_note='Onsets coalesce without early reveal. Scene cuts trim silent tails only. Speech boundaries can constrain the 220ms target.',
        evaluation_input='cached ASR word evidence' if args.words else 'fresh ASR',
        annotation_consumed_by_resolver=False)
    if args.annotation:
        reference=json.loads(Path(args.annotation).read_text(encoding='utf-8'))
        if reference['source_sha256']!=source_hash:
            raise ValueError('Annotation does not belong to source video')
        report['reproduction']=compare_annotation(reference,report['states'])
    # Burned-in references cannot supply clean overlay footage. A black source
    # proof isolates our renderer, while the left comparison retains the art.
    render_source=source
    if args.proof_background:
        render_source=out/'proof_source.mp4'
        run_ffmpeg('-y','-i',str(source),'-vf','drawbox=color=black:t=fill',
                   '-c:v','libx264','-preset','fast','-crf','18','-c:a','copy',str(render_source))
        report['review_background']='black proof canvas; source already contains burned-in typography'
    output=compose(render_source,out/'design.mp4',states,video,style)
    actual=validate_exported_video(output,video)
    report['export_video']=asdict(actual)
    report['paths']={'video':str(output),'report':str(out/'report.json'),'frames':str(out/'frames')}
    frames=out/'frames';frames.mkdir(exist_ok=True)
    capture=cv2.VideoCapture(str(source))
    sheet=Image.new('RGB',(1280,4*310),'#202020');draw=ImageDraw.Draw(sheet)
    selected=sorted(set(round(i*(len(states)-1)/11) for i in range(12))) if states else []
    for sample,idx in enumerate(selected):
        state=states[idx];t=(state.start+state.end)/2
        capture.set(cv2.CAP_PROP_POS_MSEC,t*1000);ok,frame=capture.read()
        if not ok:raise RuntimeError(f'Cannot decode review frame at {t}')
        original=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)).convert('RGBA')
        base=Image.new('RGBA',original.size,'black') if args.proof_background else original.copy()
        generated=Image.alpha_composite(base,renderer.render(state)).convert('RGB')
        pair=Image.new('RGB',(video.width*2,video.height))
        pair.paste(original.convert('RGB'),(0,0));pair.paste(generated,(video.width,0))
        pair.save(frames/f'{idx:03d}_{t:.3f}.jpg')
        thumb=pair.copy();thumb.thumbnail((640,267))
        x=sample%2*640;y=sample//2*205
        sheet.paste(thumb,(x,y+22));draw.text((x+5,y+3),f'{t:.3f}s | source / generated',fill='white')
    capture.release()
    sheet.save(out/'contact_sheet.jpg')
    report['paths']['contact_sheet']=str(out/'contact_sheet.jpg')
    if args.annotation:
        run_ffmpeg('-y','-i',str(source),'-i',str(output),'-filter_complex','[0:v][1:v]hstack=inputs=2[v]',
                   '-map','[v]','-map','0:a?','-c:v','libx264','-preset','fast','-crf','20','-c:a','aac',str(out/'comparison.mp4'))
        report['paths']['comparison_video']=str(out/'comparison.mp4')
    (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    metrics=report.get('reproduction',{}).get('metrics',{})
    lines=['# DesignSystem evaluation','',f'Input: {source.name}',f'Policy: {args.system} / {args.variant}',
           '',f'{len(states)} states; {len(placements)} segments; {len(words)} source words.',
           'Deterministic policy, geometry and every raster: verified twice.',
           'Source transcript, timing and semantic spans: unchanged.',
           '', '## Agreement with sampled reference','']
    lines += [f'- {name}: {value}' for name,value in metrics.items()]
    lines += ['', '## Artifacts','',*[f'- {name}: {value}' for name,value in report['paths'].items()]]
    (out/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(dict(states=len(states),segments=len(placements),metrics=metrics,output=str(output)),indent=2),flush=True)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video',required=True)
    parser.add_argument('--words',help='Existing ASR Word JSON, read without transcript/timing edits')
    parser.add_argument('--system',required=True)
    parser.add_argument('--variant',required=True)
    parser.add_argument('--category',default=None,help='Semantic evidence only; never selects a DesignSystem')
    parser.add_argument('--annotation')
    parser.add_argument('--proof-background',action='store_true')
    parser.add_argument('--output',required=True)
    evaluate(parser.parse_args())


if __name__=='__main__':
    main()
