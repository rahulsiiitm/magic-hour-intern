"""Export continuous prosody timelines and listening clips for saved intervals."""
import argparse
import csv
import html
import json
from pathlib import Path
import subprocess
import time

from scripts.evaluate_audio_tone import obtain_timestamps
from scripts.prosody_signal import analyze_prosody


def select_regions(rows):
    groups = dict(
        peaks=sorted(range(len(rows)),key=lambda i:-rows[i]['smoothed_prosody_intensity'])[:5],
        lows=sorted(range(len(rows)),key=lambda i:rows[i]['smoothed_prosody_intensity'])[:5],
        rises=sorted(range(1,len(rows)),key=lambda i:-(rows[i]['smoothed_prosody_intensity']-rows[i-1]['smoothed_prosody_intensity']))[:3],
        falls=sorted(range(1,len(rows)),key=lambda i:rows[i]['smoothed_prosody_intensity']-rows[i-1]['smoothed_prosody_intensity'])[:3])
    return groups


def export_review(report, video, output, clips=False):
    from magic_hour_subtitles.ffmpeg import get_ffmpeg_exe
    rows=report['segments']
    groups=select_regions(rows)
    selected=sorted(set(i for values in groups.values() for i in values))
    columns=['start','end','transcript','relative_energy','energy_slope','relative_pitch',
             'pitch_slope','pitch_variation','contextual_rate','rate_change',
             'pause_before','pause_after','raw_prosody_intensity','smoothed_prosody_intensity','confidence']
    with output.with_suffix('.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore')
        writer.writeheader(); writer.writerows(rows)
    def display(v):
        return f'{v:.3f}' if isinstance(v,float) else str(v if v is not None else 'unavailable')
    lines=['| '+' | '.join(columns)+' |','|'+'|'.join(['---']*len(columns))+'|']
    lines += ['| '+' | '.join(display(row[c]).replace('|','/') for c in columns)+' |' for row in rows]
    output.with_suffix('.md').write_text('\n'.join(lines),encoding='utf-8')
    directory=output.parent/(output.stem+'_clips')
    commands=[]; links={}
    for i in selected:
        row=rows[i]
        first=rows[max(0,i-1)]['start'] if i in groups['rises']+groups['falls'] else row['start']
        start=max(0,first-.35); duration=row['end']+.35-start
        target=directory/f'{i:02d}_{row["start"]:.2f}.mp4'
        args=[get_ffmpeg_exe(),'-hide_banner','-loglevel','error','-y','-ss',str(start),'-i',str(video),
              '-t',str(duration),'-c:v','libx264','-preset','veryfast','-c:a','aac',str(target)]
        commands.append(args)
        if clips:
            directory.mkdir(exist_ok=True)
            subprocess.run(args,check=True)
        links[i]=target.relative_to(output.parent).as_posix()
    page=['<!doctype html><meta charset="utf-8"><title>Prosody listening review</title>',
          '<style>body{font:14px system-ui;margin:24px}table{border-collapse:collapse}td,th{padding:7px;border:1px solid #bbb}video{width:480px}tr:nth-child(even){background:#eee}</style>',
          '<h1>Continuous prosody review</h1><p>Listen first; confidence is acoustic support, not perceptual accuracy. All motion values are hypothetical style multipliers.</p>']
    for i in selected:
        row=rows[i]; tags=[key for key,values in groups.items() if i in values]
        page += [f'<h2>{row["start"]:.2f}–{row["end"]:.2f}: {html.escape(row["transcript"])}</h2>',
                 f'<p>{", ".join(tags)}; raw {row["raw_prosody_intensity"]:.3f}; smoothed {row["smoothed_prosody_intensity"]:.3f}; confidence {row["confidence"]:.3f}</p>',
                 f'<video controls preload="none" src="{links[i]}"></video>',
                 '<pre>'+html.escape(json.dumps(row['motion_preview'],indent=2))+'</pre>']
    page.append('<h2>Full chronological timeline</h2><table><tr>'+''.join(f'<th>{c}</th>' for c in columns)+'</tr>')
    for row in rows:
        page.append('<tr>'+''.join('<td>'+html.escape(display(row[c]))+'</td>' for c in columns)+'</tr>')
    page.append('</table>')
    output.with_suffix('.html').write_text('\n'.join(page),encoding='utf-8')
    output.with_name(output.stem+'_ffmpeg_commands.json').write_text(json.dumps(commands,indent=2),encoding='utf-8')
    return dict(groups=groups,selected_indices=selected,clips=len(selected) if clips else 0)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video',type=Path)
    parser.add_argument('--metadata',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--make-review-clips',action='store_true')
    args=parser.parse_args(argv)
    if args.output.suffix!='.json' or args.output.resolve() in (args.video.resolve(),args.metadata.resolve()):
        parser.error('Use a separate .json output path')
    from faster_whisper.audio import decode_audio
    from magic_hour_subtitles.forced_alignment import _audio_time_offset
    start=time.perf_counter(); audio=decode_audio(str(args.video),sampling_rate=16000)
    decoded=time.perf_counter(); offset=_audio_time_offset(args.video)
    probed=time.perf_counter()
    captions,words,_,source=obtain_timestamps(audio,offset,args.video,args.metadata)
    acquired=time.perf_counter()
    report=analyze_prosody(audio,captions,words,audio_offset=offset)
    report.update(input_video=str(args.video.resolve()),metadata=str(args.metadata.resolve()),
                  timestamp_source=source,runtime_seconds=dict(audio_decode=decoded-start,
                  offset_probe=probed-decoded,timestamp_acquisition=acquired-probed,
                  **report['analysis_runtime_seconds']))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    report['review']=export_review(report,args.video.resolve(),args.output.resolve(),args.make_review_clips)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(dict(output=str(args.output),runtime=report['runtime_seconds'],review=report['review']),indent=2))


if __name__=='__main__':
    main()
