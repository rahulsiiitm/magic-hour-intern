"""Analyze reference edits; no renderer execution or new edited-video output."""
import argparse
import csv
import html
import json
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from faster_whisper.audio import decode_audio
from magic_hour_subtitles.ffmpeg import get_video_info
from magic_hour_subtitles.forced_alignment import _audio_time_offset
from scripts.evaluate_audio_tone import obtain_timestamps
from scripts.prosody_signal import analyze_prosody
from scripts.creative_editing import CreativeSegment, associate, shot_intervals, validate_timeline


def audio_events(audio, offset, sr=16000):
    """Mixed-track spectral-flux accents, NOT separated music or beat tracking."""
    size,hop=1024,320
    if len(audio)<size: return [],[]
    frames=np.lib.stride_tricks.sliding_window_view(audio,size)[::hop]
    spectra=abs(np.fft.rfft(frames*np.hanning(size),axis=1))
    flux=np.r_[0,np.maximum(0,np.diff(spectra,axis=0)).mean(axis=1)]
    rms=np.sqrt(np.mean(frames**2,axis=1))
    cutoff=float(np.median(flux)+3*max(np.median(abs(flux-np.median(flux))),1e-6))
    events=[]
    for i in range(1,len(flux)-1):
        t=offset+(i*hop+size/2)/sr
        if flux[i]>cutoff and flux[i]>=max(flux[i-1],flux[i+1]) and (not events or t-events[-1]['time']>.2):
            events.append(dict(time=float(t),type='mixed_audio_onset_candidate',strength=float(flux[i]),
                               attribution='speech/music/percussion ambiguous'))
    envelope=[dict(time=float(offset+(i*hop+size/2)/sr),rms=float(rms[i])) for i in range(0,len(rms),10)]
    return events,envelope


def sample(video, out):
    capture=cv2.VideoCapture(str(video)); fps=capture.get(cv2.CAP_PROP_FPS)
    if not capture.isOpened() or fps<=0: raise ValueError('Cannot decode video')
    previous=None; scores=[]; frames=[]; index=0; stride=max(1,round(fps/5))
    try:
        while True:
            ok,raw=capture.read()
            if not ok: break
            if index%stride==0:
                small=cv2.resize(raw,(96,96)); hsv=cv2.cvtColor(small,cv2.COLOR_BGR2HSV)
                hist=cv2.calcHist([hsv],[0,1],None,[24,16],[0,180,0,256]); cv2.normalize(hist,hist)
                diff=0. if previous is None else cv2.compareHist(previous[0],hist,cv2.HISTCMP_BHATTACHARYYA)
                motion=0. if previous is None else float(np.mean(abs(small.astype(float)-previous[1]))/255)
                scores.append(dict(time=index/fps,cut_score=float(diff),motion=motion))
                previous=(hist,small.astype(float))
                image=Image.fromarray(cv2.cvtColor(raw,cv2.COLOR_BGR2RGB)); image.thumbnail((360,360))
                frames.append((index/fps,image))
            index+=1
    finally: capture.release()
    if not frames: raise ValueError('No frames')
    # Conservative paired histogram/pixel change; timestamps accurate only to sample period.
    cuts=[s['time'] for s in scores if s['cut_score']>.48 and s['motion']>.10]
    sheetframes=frames[::5]
    sheet=Image.new('RGB',(6*240,((len(sheetframes)+5)//6)*270),'#202020'); draw=ImageDraw.Draw(sheet)
    for i,(t,img) in enumerate(sheetframes):
        tile=ImageOps.contain(img,(240,240)); x=i%6*240;y=i//6*270
        sheet.paste(tile,(x,y)); draw.text((x+4,y+242),f'{t:.2f}s',fill='white')
    sheet.save(out/'contact_sheet.jpg')
    return cuts,scores,frames


def export(report,out,video):
    rows=report['segments']; (out/'timeline.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    with (out/'timeline.csv').open('w',newline='',encoding='utf-8-sig') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]) if rows else []);writer.writeheader();writer.writerows(rows)
    md=['# Creative reference timeline','Observations and interpretations are separate. Cut timestamps are 5-fps candidates; text intervals require review.']
    page=['<!doctype html><meta charset="utf-8"><title>Creative review</title>',
          '<style>body{background:#171717;color:#eee;font:16px system-ui;max-width:1000px;margin:auto}img{max-width:300px}article{border-top:1px solid #777;padding:20px}video{max-height:480px;max-width:100%}</style>',
          f'<video id="v" controls src="{html.escape(video.as_uri())}"></video>']
    for r in rows:
        md.extend([f'\n## {r["start"]:.2f}–{r["end"]:.2f}',f'Speech: {r["transcript"] or "No ASR words in interval; not proof of silence."}',
                   f'Observation: {r["observation"]}',f'Interpretation: {r["creative_reason"]}',f'Typography: {r["typography_role"]}; {r["placement"]}',
                   f'Audio associations: {r["music_event"]}',f'Evidence: {r["evidence_source"]}; confidence {r["confidence"]}'])
        page.append(f'<article><button onclick="v.currentTime={r["start"]};v.play()">Play {r["start"]:.2f}–{r["end"]:.2f}</button><br><img src="{r["frame"]}"><pre style="white-space:pre-wrap">{html.escape(json.dumps(r,indent=2))}</pre></article>')
    (out/'report.md').write_text('\n\n'.join(md),encoding='utf-8')
    (out/'review.html').write_text('\n'.join(page),encoding='utf-8')


class CreativeEditingAnalyzer:
    def analyze(self,video,out,annotations=None):
        video=Path(video).resolve();out=Path(out);out.mkdir(parents=True,exist_ok=True)
        started=time.perf_counter(); info=get_video_info(video)
        cuts,scores,frames=sample(video,out)
        visual_time=time.perf_counter()-started
        cached=out/'acoustic_cache.json'
        if cached.exists():
            acoustic=json.loads(cached.read_text(encoding='utf-8'))
            if acoustic['video']!=str(video) or acoustic['size']!=video.stat().st_size: raise ValueError('Stale cache')
        else:
            audio=decode_audio(str(video),sampling_rate=16000); offset=_audio_time_offset(video)
            captions,words,_,source=obtain_timestamps(audio,offset,video)
            onsets,envelope=audio_events(audio,offset)
            acoustic=dict(video=str(video),size=video.stat().st_size,captions=captions,words=words,
                          timestamp_source=source,onsets=onsets,envelope=envelope,
                          prosody=analyze_prosody(audio,captions,words,audio_offset=offset))
            cached.write_text(json.dumps(acoustic,indent=2),encoding='utf-8')
        observations=json.loads(Path(annotations).read_text(encoding='utf-8')) if annotations else []
        for a in observations:
            if not 0<=a['start']<a['end']<=info.duration: raise ValueError('Invalid review interval')
        from magic_hour_subtitles.models import Caption, Word
        from magic_hour_subtitles.caption_analysis import analyze_captions
        semantic_plans=analyze_captions([Caption([Word(w['text'],w['start'],w['end'])
            for w in acoustic['words'] if c['start']<=(w['start']+w['end'])/2<c['end']])
            for c in acoustic['captions'] if any(c['start']<=(w['start']+w['end'])/2<c['end'] for w in acoustic['words'])])
        intervals=shot_intervals(cuts,info.duration)
        # Review annotations may add creative/text boundaries without replacing detected shots.
        boundaries=sorted(set([x for interval in intervals for x in interval]+[a[k] for a in observations for k in ('start','end')]))
        semantic_events=[dict(time=c[k],type='speech_'+k,text=c['text']) for c in acoustic['captions'] for k in ('start','end')]
        segments=[]
        for start,end in zip(boundaries,boundaries[1:]):
            transcript=' '.join(w['text'] for w in acoustic['words'] if start<=(w['start']+w['end'])/2<end)
            nearest=min(frames,key=lambda f:abs(f[0]-(start+end)/2)); image_name=f'frame_{len(segments):03d}.jpg'; nearest[1].save(out/image_name)
            motion=[s['motion'] for s in scores if start<=s['time']<end]
            segment=CreativeSegment(start,end,transcript=transcript,visual_motion=float(np.mean(motion)) if motion else 0.,
                music_event=associate(start,acoustic['onsets']),semantic_event=associate(start,semantic_events),frame=image_name,
                editorial_action='TRANSITION' if start in cuts else 'HOLD_SHOT',
                observation='Visual cut candidate at boundary.' if start in cuts else 'No detected visual cut at this boundary.')
            plans=[p for p in semantic_plans if p.caption.start<end and p.caption.end>start]
            heroes=[p.caption.words[p.v3_hero_index].text for p in plans if p.v3_hero_index is not None]
            segment.hero_phrase=' / '.join(heroes) or None
            segment.semantic_function='question' if '?' in transcript else 'unclear'
            energies=[e['rms'] for e in acoustic['envelope'] if start<=e['time']<end]
            segment.mixed_audio_energy=float(np.mean(energies)) if energies else None
            segment.prosody_event=[dict(start=p['start'],end=p['end'],relative_energy=p['relative_energy'],
                                        trend=p['energy_rise'],confidence=p['confidence'],
                                        source='caption-window mixed-track prosody; not isolated voice')
                                   for p in acoustic['prosody']['segments'] if p['start']<end and p['end']>start]
            for a in observations:
                if a['start']<=start and end<=a['end']:
                    for k,v in a.items():
                        if k not in ('start','end') and hasattr(segment,k): setattr(segment,k,v)
                    segment.evidence_source='model visual review of sampled frames; interval bounds approximate'
            if segment.speech_status.startswith('unreliable'):
                segment.hero_phrase=None
                segment.transcript='[Unverified English ASR candidate excluded; see acoustic.words]'
            segments.append(segment)
        validate_timeline(segments,info.duration)
        report=dict(schema_version=1,input_video=str(video),duration=info.duration,
                    segments=[s.to_dict() for s in segments],shot_candidates=cuts,visual_scores=scores,
                    acoustic=acoustic,runtime=dict(visual_seconds=visual_time,total_seconds=time.perf_counter()-started),
                    limitations=['No source separation: onsets and energy belong to mixed soundtrack, not proven music beats.',
                                 'ASR word timestamps, not forced alignment; sung lyrics may be transcribed as speech.',
                                 'No OCR/VLM: unreviewed typography, subjects and intent remain unknown.',
                                 'Text onset/exit animation and musical phrases are not automatically inferred.'])
        export(report,out,video);return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('video',type=Path)
    parser.add_argument('--output-dir',type=Path,required=True);parser.add_argument('--annotations',type=Path)
    args=parser.parse_args();r=CreativeEditingAnalyzer().analyze(args.video,args.output_dir,args.annotations)
    print(json.dumps(dict(duration=r['duration'],shots=len(r['shot_candidates'])+1,segments=len(r['segments']),runtime=r['runtime'])))
