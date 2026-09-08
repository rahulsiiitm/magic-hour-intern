"""Strict input projection, independent planning, then reference-only comparison."""
from dataclasses import asdict
import argparse
import csv
import html
import json
from pathlib import Path
import time
from PIL import Image, ImageDraw, ImageOps

from scripts.creative_planner import CreativeContext, CreativePlanner, semantic_features


def build_context(report):
    """Allowlist projection. No reference actions/type/layout/reasons/cut times."""
    # Collapse/reorder visual observations into an inventory; no reference sequence.
    inventory=set()
    for r in report['segments']:
        kind='face' if r['shot_type']=='speaker / talking head' else 'scenic' if r['shot_type'] in ('scenic shot','environment shot') else 'other'
        subject=r['visual_subject']
        if subject!='unreviewed': inventory.add((kind,subject))
    shots=[dict(kind=k,subject=s,confidence=.75) for k,s in sorted(inventory)]
    # Existing ASR quality judgment is content validation, not an edit decision.
    trusted=not any(r.get('speech_status','').startswith('unreliable') for r in report['segments'])
    words=report['acoustic']['words'] if trusted else []
    beats=[];pending=[]
    from magic_hour_subtitles.models import Caption, Word
    from magic_hour_subtitles.caption_analysis import analyze_captions
    for i,w in enumerate(words):
        pending.append(w)
        if w['end']-pending[0]['start']>=3 or w['text'].endswith(('.', '?', '!')) or i==len(words)-1:
            text=' '.join(x['text'] for x in pending);sem=semantic_features(text)
            plan=analyze_captions([Caption([Word(x['text'],x['start'],x['end']) for x in pending])])[0]
            beats.append(dict(start=pending[0]['start'],end=min(report['duration'],w['end']),text=text,
                              function=sem['function'],importance=sem['importance'],
                              hero=plan.caption.words[plan.v3_hero_index].text if plan.v3_hero_index is not None else None,
                              confidence=sum(x.get('confidence',.5) for x in pending)/len(pending)))
            pending=[]
    prosody=[{k:r[k] for k in ('start','end','relative_energy','energy_rise','relative_rate','confidence')}
             for r in report['acoustic']['prosody']['segments']] if trusted else []
    # Mixed accents are available but never promoted to proven music events.
    onsets=[dict(time=e['time'],strength=1.,confidence=.2,source='unseparated_audio_onset') for e in report['acoustic']['onsets']]
    return CreativeContext(report['duration'],'unspecified',beats,prosody,onsets,shots,
        dict(semantics='rederived from ASR; no reference semantic judgments',
             visuals='unordered reviewed subject inventory; no timestamps or framing',
             music='mixed-track accents not validated beats',
             limitation='Selected source footage and soundtrack already embody human choices; not a raw-footage experiment.'))


def family(action):
    if action in {'CUT_TO_BROLL','CUT_TO_SCENIC'}: return 'supporting_visual'
    if action in {'RETURN_TO_SPEAKER','STAY_ON_SPEAKER','RETURN_TO_PRIMARY','STAY_ON_PRIMARY'}: return 'primary'
    if action in {'HOLD_SHOT','SLOW_HOLD','NO_ACTION'}: return 'restraint'
    return 'other'


def event_matches(planned,observed,tolerance=.5):
    available=set(range(len(observed)));matches=0
    for t in planned:
        eligible=[i for i in available if abs(observed[i]-t)<=tolerance]
        if eligible:
            i=min(eligible,key=lambda i:abs(observed[i]-t));available.remove(i);matches+=1
    return dict(matches=matches,planned_count=len(planned),observed_count=len(observed),
                precision=matches/len(planned) if planned else None,
                recall=matches/len(observed) if observed else None,tolerance_seconds=tolerance)


def compare(decisions,report,context):
    comparisons=[];totals=dict(action_family=0.,typography_role=0.,restraint=0.,broll_intent=0.)
    # Duration weighting avoids scores being dominated by arbitrary segmentation.
    for d in decisions:
        for r in report['segments']:
            overlap=max(0.,min(d.end,r['end'])-max(d.start,r['start']))
            if not overlap: continue
            af=family(d.visual_action)==family(r['editorial_action'])
            rf='NO_TEXT' if r['text_present'] is False else r['typography_role']
            restraint=family(d.visual_action)=='restraint';rr=family(r['editorial_action'])=='restraint'
            agreements=dict(action_family=af,typography_role=d.typography_role==rf,restraint=restraint==rr,
                            broll_intent=d.broll_intent['should_use']==(r['editorial_action']=='CUT_TO_BROLL'))
            for k,v in agreements.items(): totals[k]+=overlap*int(v)
            failures=[]
            if not af: failures.append('planner_under_editing' if restraint else 'semantic_or_visual_context_mismatch')
            if not agreements['typography_role']:failures.append('typography_role_mismatch_or_missing_lyric_semantics')
            comparisons.append(dict(start=max(d.start,r['start']),end=min(d.end,r['end']),
                transcript=d.transcript,frame=r['frame'],planner=d.to_dict(),
                reference={k:r[k] for k in ('editorial_action','typography_role','creative_reason','observation')},
                agreement=agreements,failure_hypotheses=failures))
    planned_events=[d.start for d in decisions if d.start>0 and d.visual_action in ('CUT_TO_BROLL','CUT_TO_SCENIC','RETURN_TO_PRIMARY')]
    metrics={k+'_duration_agreement':v/report['duration'] for k,v in totals.items()}
    metrics['edit_events']=event_matches(planned_events,report['shot_candidates'])
    trusted=[e['time'] for e in context.music_timeline if e['confidence']>=.7]
    metrics['trusted_music_alignment_rate']=sum(any(abs(t-e)<=.25 for e in trusted) for t in planned_events)/len(planned_events) if trusted and planned_events else None
    metrics['semantic_beat_coverage']=sum(any(d.start<b['end'] and d.end>b['start'] for d in decisions) for b in context.semantic_beats)/len(context.semantic_beats) if context.semantic_beats else None
    metrics['notes']='Structural agreement against approximate reviewed intervals, NOT quality. Beat coverage measures timeline inclusion, not understanding. Binary agreement includes true negatives. Mixed music is excluded.'
    return metrics,comparisons


def evaluate(source,out):
    start=time.perf_counter();source=Path(source);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    report=json.loads(source.read_text(encoding='utf-8'));context=build_context(report)
    planner_start=time.perf_counter();decisions=CreativePlanner().plan(context);planning=time.perf_counter()-planner_start
    metrics,comparisons=compare(decisions,report,context)
    payload=dict(schema_version=1,context=context.to_dict(),decisions=[d.to_dict() for d in decisions],metrics=metrics,
                 runtime_seconds=dict(planner=planning,total_before_exports=time.perf_counter()-start))
    (out/'planner.json').write_text(json.dumps(payload,indent=2,allow_nan=False),encoding='utf-8')
    with (out/'planner.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(payload['decisions'][0]));writer.writeheader();writer.writerows(payload['decisions'])
    md=['# Independent planner vs observed reference',json.dumps(metrics,indent=2),
        'Comparison fields enter only AFTER plan generation. Failure labels are hypotheses. Source footage itself is already edited.']
    page=['<!doctype html><meta charset="utf-8"><title>Planner comparison</title><style>body{font:16px system-ui;background:#191919;color:white}article{border-top:1px solid #888;padding:12px}img{max-width:300px}pre{white-space:pre-wrap}</style>']
    for c in comparisons:
        summary=f'{c["start"]:.2f}–{c["end"]:.2f}: {c["planner"]["visual_action"]} / reference {c["reference"]["editorial_action"]}'
        md.extend([f'\n## {summary}',c['transcript'],str(c['agreement']),str(c['failure_hypotheses']),*c['planner']['reasons']])
        frame=(source.parent/c['frame']).resolve().as_uri()
        page.append(f'<article><h3>{html.escape(summary)}</h3><img src="{frame}"><pre>{html.escape(json.dumps(c,indent=2))}</pre></article>')
    (out/'planner_vs_reference.md').write_text('\n\n'.join(md),encoding='utf-8')
    (out/'planner_vs_reference.html').write_text('\n'.join(page),encoding='utf-8')
    selected=[d for d in decisions if d.visual_action.startswith(('CUT','RETURN'))] or decisions[:6]
    sheet=Image.new('RGB',(4*280,((len(selected)+3)//4)*280),'#202020');draw=ImageDraw.Draw(sheet)
    for i,d in enumerate(selected):
        r=min(report['segments'],key=lambda r:abs((r['start']+r['end'])/2-(d.start+d.end)/2))
        with Image.open(source.parent/r['frame']) as img:tile=ImageOps.contain(img,(280,230));sheet.paste(tile,(i%4*280,i//4*280))
        draw.text((i%4*280+4,i//4*280+235),f'{d.start:.2f} {d.visual_action}',fill='white')
    sheet.save(out/'planned_points.jpg')
    print(json.dumps(dict(source=str(source),metrics=metrics,runtime=payload['runtime_seconds']),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('timeline',type=Path);p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args();evaluate(a.timeline,a.output_dir)
