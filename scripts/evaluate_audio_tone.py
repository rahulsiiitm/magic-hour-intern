"""Evaluate relative delivery without invoking or changing caption rendering."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import subprocess
import sys
import time
import numpy as np

if __package__ in {None, ''}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.audio_tone import BaseStylePreview, analyze, robust_baseline, tone_label
from scripts.benchmark_utils import write_json


def _base_style(data):
    config = data.get('configuration', {}) if data else {}
    style, layout = config.get('style', {}), config.get('layout', {})
    return BaseStylePreview(
        entrance_duration_ms=float(style.get('caption_enter_duration_ms', 200)),
        font_family=str(style.get('font_pair', 'preserve-base-style')),
        placement_policy=str(layout.get('position', 'preserve-base-style')))


def obtain_timestamps(audio, offset, video, metadata=None):
    if metadata:
        data = json.loads(Path(metadata).read_text(encoding='utf-8'))
        declared = data.get('input_video')
        if declared and Path(declared).resolve() != Path(video).resolve():
            raise ValueError('Metadata input_video does not match the supplied video')
        return data['captions'], data.get('words'), _base_style(data), 'saved-caption-metadata'
    from magic_hour_subtitles.transcriber import _load_model
    from magic_hour_subtitles.models import Word
    from magic_hour_subtitles.caption_chunker import chunk_words
    from magic_hour_subtitles.transcript_normalizer import normalize_transcript_words
    from magic_hour_subtitles.ffmpeg import get_video_info
    model = _load_model('small.en', 'cpu', 'int8')
    transcribed, _ = model.transcribe(audio, language='en', word_timestamps=True,
                                     vad_filter=True, condition_on_previous_text=False,
                                     beam_size=5)
    word_objects = [Word(w.word.strip(), w.start+offset, w.end+offset,
                         confidence=float(w.probability))
                    for segment in transcribed for w in (segment.words or [])
                    if w.word.strip() and w.start is not None and w.end is not None]
    word_objects = normalize_transcript_words(word_objects)
    info = get_video_info(video)
    captions = chunk_words(word_objects, portrait=info.height>info.width)
    words = [{'text':w.text, 'start':w.start, 'end':w.end,
              'confidence':w.confidence} for w in word_objects]
    rows = [{'start':c.start, 'end':c.end, 'text':c.text,
             'word_count':len(c.words)} for c in captions]
    return rows, words, BaseStylePreview(), 'ASR-existing-chunker'


def _rank(values):
    order = np.argsort(np.asarray(values), kind='stable')
    ranks = np.empty(len(order), dtype=float); ranks[order] = np.arange(len(order))
    return ranks


def _correlation(a, b):
    if len(a) < 2 or np.std(a) == 0 or np.std(b) == 0:
        return None
    return float(np.corrcoef(_rank(a), _rank(b))[0,1])


def _labels(values, rows):
    return [tone_label(value, row['intensity'], row['supported']) for value,row in zip(values,rows)]


def ablation_summary(rows):
    variants = {name:[r['ablation_arousal'][name] for r in rows]
                for name in ('energy_only','energy_context_rate','energy_context_rate_pitch')}
    main = variants['energy_context_rate_pitch']
    pitch_variations = [r['pitch_variation_semitones'] if r['pitch_variation_semitones'] is not None else np.nan for r in rows]
    pause_ratios = [r['pause_ratio'] for r in rows]
    variation_base = robust_baseline(pitch_variations, .5)
    pause_base = robust_baseline(pause_ratios, .05)
    exploratory = {
        'plus_pitch_variation':[float(np.clip(v+.03*((p-variation_base['median'])/variation_base['scale'] if np.isfinite(p) else 0),0,1)) for v,p in zip(main,pitch_variations)],
        'plus_pause_ratio':[float(np.clip(v-.03*((p-pause_base['median'])/pause_base['scale']),0,1)) for v,p in zip(main,pause_ratios)],
    }
    all_variants = {**variants, **exploratory}
    main_labels = _labels(main, rows)
    result = {}
    for name, values in all_variants.items():
        labels = _labels(values, rows)
        result[name] = {
            'rank_correlation_to_main':_correlation(values, main),
            'labels':dict(Counter(labels)),
            'label_changes_vs_main':sum(a != b for a,b in zip(labels,main_labels)),
            'adjacent_label_flips':sum(a != b for a,b in zip(labels,labels[1:])),
        }
    raw_labels = [r['raw_label'] for r in rows]
    smooth_labels = [r['tone_label'] for r in rows]
    result['smoothing'] = {
        'changed_segments':sum(a != b for a,b in zip(raw_labels,smooth_labels)),
        'raw_adjacent_flips':sum(a != b for a,b in zip(raw_labels,raw_labels[1:])),
        'smoothed_gated_adjacent_flips':sum(a != b for a,b in zip(smooth_labels,smooth_labels[1:])),
    }
    return result


def select_review_segments(rows, count=12):
    if not rows:
        return []
    groups = [
        sorted(range(len(rows)), key=lambda i:rows[i]['smoothed_arousal'])[:3],
        sorted(range(len(rows)), key=lambda i:abs(rows[i]['smoothed_arousal']-.5))[:3],
        sorted(range(len(rows)), key=lambda i:-rows[i]['smoothed_arousal'])[:3],
        sorted(range(len(rows)), key=lambda i:rows[i]['confidence'])[:3],
        sorted(range(len(rows)), key=lambda i:rows[i]['duration'])[:3],
    ]
    chosen = []
    for group in groups:
        for index in group:
            if index not in chosen:
                chosen.append(index)
            if len(chosen) == count:
                return [rows[i] for i in sorted(chosen)]
    return [rows[i] for i in sorted(chosen)]


def _review_fields(row):
    preview = row['tone_modulation_preview']
    base, proposed, result = preview['base'], preview['proposed'], preview['result']
    return {
        'timestamp':f"{row['start']:.2f}-{row['end']:.2f}",
        'transcript':row['transcript'],
        'local_speaking_rate':row['local_speaking_rate'],
        'contextual_speaking_rate':row['contextual_speaking_rate'],
        'normalized_energy':row['normalized_energy'],
        'pitch_variation':row['pitch_variation_semitones'],
        'raw_arousal':row['raw_arousal'], 'smoothed_arousal':row['smoothed_arousal'],
        'intensity':row['intensity'], 'label':row['tone_label'],
        'confidence':row['confidence'], 'explanation':row['heuristic_explanation'],
        'base_entrance_ms':base['entrance_duration_ms'],
        'base_hero_scale':base['hero_scale'], 'base_glow':base['glow_strength'],
        'base_emphasis':base['emphasis_strength'], 'base_font':base['font_family'],
        'base_placement':base['placement_policy'],
        'proposed_entrance_factor':proposed['entrance_duration_factor'],
        'proposed_hero_factor':proposed['hero_scale_factor'],
        'proposed_glow_factor':proposed['glow_factor'],
        'proposed_emphasis_factor':proposed['emphasis_factor'],
        'preview_applied':preview['applied'],
        'preview_entrance_ms':result['entrance_duration_ms'],
        'preview_hero_scale':result['hero_scale'],
        'preview_glow':result['glow_strength'],
        'preview_emphasis':result['emphasis_strength'],
    }


def write_review_artifacts(output, video, rows, make_clips=False):
    from magic_hour_subtitles.ffmpeg import get_ffmpeg_exe
    ffmpeg_exe = get_ffmpeg_exe()
    review = [_review_fields(row) for row in select_review_segments(rows)]
    csv_path = output.with_name(output.stem+'_review.csv')
    md_path = output.with_name(output.stem+'_review.md')
    command_path = output.with_name(output.stem+'_review_clips.ps1')
    if review:
        with csv_path.open('w',newline='',encoding='utf-8') as handle:
            writer=csv.DictWriter(handle,fieldnames=list(review[0])); writer.writeheader(); writer.writerows(review)
        headings=list(review[0]); lines=['| '+' | '.join(headings)+' |','|'+'|'.join(['---']*len(headings))+'|']
        for row in review:
            lines.append('| '+' | '.join(str(row[h]).replace('|','/') for h in headings)+' |')
        md_path.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    clip_dir=output.with_name(output.stem+'_review_clips')
    if make_clips and clip_dir.is_dir():
        for old_clip in clip_dir.glob('*.mp4'):
            old_clip.unlink()
    commands=[]
    for index,row in enumerate(select_review_segments(rows),1):
        start=max(0,row['start']-.35); duration=row['end']-row['start']+.70
        target=clip_dir/f"{index:02d}_{row['tone_label'].lower()}_{row['start']:.2f}.mp4"
        commands.append(f'& "{ffmpeg_exe}" -hide_banner -loglevel error -y -ss {start:.3f} -i "{Path(video).resolve()}" -t {duration:.3f} -c:v libx264 -preset veryfast -c:a aac "{target.resolve()}"')
        if make_clips:
            clip_dir.mkdir(parents=True,exist_ok=True)
            subprocess.run([ffmpeg_exe,'-hide_banner','-loglevel','error','-y','-ss',f'{start:.3f}','-i',str(Path(video).resolve()),'-t',f'{duration:.3f}','-c:v','libx264','-preset','veryfast','-c:a','aac',str(target.resolve())],check=True)
    command_path.write_text('\n'.join(commands)+'\n',encoding='utf-8')
    return {'csv':str(csv_path),'markdown':str(md_path),'clip_commands':str(command_path),'clip_directory':str(clip_dir) if make_clips else None,'count':len(review)}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video',type=Path); parser.add_argument('--metadata',type=Path)
    parser.add_argument('--output',type=Path,default=Path('outputs/audio_tone/report.json'))
    parser.add_argument('--make-review-clips',action='store_true')
    args=parser.parse_args(argv)
    if args.output.resolve() in {args.video.resolve(),args.metadata.resolve() if args.metadata else None}:
        parser.error('Output must not overwrite video or metadata')
    from faster_whisper.audio import decode_audio
    from magic_hour_subtitles.forced_alignment import _audio_time_offset
    started=time.perf_counter(); audio=decode_audio(str(args.video),sampling_rate=16000)
    decoded=time.perf_counter(); offset=_audio_time_offset(args.video); offset_probed=time.perf_counter()
    captions,words,base_style,source=obtain_timestamps(audio,offset,args.video,args.metadata)
    timestamped=time.perf_counter(); report=analyze(audio,captions,audio_offset=offset,words=words,base_style=base_style)
    analyzed=time.perf_counter()
    report.update(schema_version=2,input_video=str(args.video.resolve()),captions=captions,words=words,
                  segment_source=source,audio_offset=offset,sample_rate=16000,
                  ablation=ablation_summary(report['segments']),
                  runtime_seconds={'audio_decode':decoded-started,
                                   'audio_offset_probe':offset_probed-decoded,
                                   'timestamp_acquisition':timestamped-offset_probed,
                                   **report['analysis_runtime_seconds'],
                                   'tone_analysis_total':analyzed-timestamped,
                                   'total_before_artifact_writes':analyzed-started},
                  limitations=['Relative delivery estimate, not emotion recognition; valence is null.','Music, noise, multiple speakers and edits can confound features.','Confidence measures evidence support, not calibrated correctness.'])
    args.output.parent.mkdir(parents=True,exist_ok=True); write_json(args.output,report)
    rows=report['segments']
    if rows:
        with args.output.with_suffix('.csv').open('w',newline='',encoding='utf-8') as handle:
            fields=[k for k in rows[0] if k not in {'tone_profile','warnings','ablation_arousal','tone_modulation_preview'}]
            writer=csv.DictWriter(handle,fieldnames=fields,extrasaction='ignore'); writer.writeheader(); writer.writerows(rows)
    review=write_review_artifacts(args.output,args.video,rows,args.make_review_clips)
    report['review_artifacts']=review; write_json(args.output,report)
    print(json.dumps({'output':str(args.output),'labels':dict(Counter(r['tone_label'] for r in rows)),'runtime':report['runtime_seconds'],'review':review},indent=2))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
