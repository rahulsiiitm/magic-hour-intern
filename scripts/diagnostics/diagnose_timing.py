#!/usr/bin/env python3
"""Timing diagnostic tool for word reveal timing across the subtitle pipeline.

Traces each word from:
- raw faster-whisper ASR start/end
- caption start/end
- final visual reveal start
- final settled time
- visual_reveal_start - raw_ASR_start offset
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from magic_hour_subtitles.core.models import Word, Caption, VideoInfo, StyleConfig, LayoutConfig
from magic_hour_subtitles._4_layout.layout import LayoutEngine, resolve_visual_config
from magic_hour_subtitles._3_creative.planning.caption_analysis import analyze_captions
from magic_hour_subtitles._2_speech.caption_chunker import chunk_words, refine_phrase_boundaries


def audit_plan(plan_path: Path, source: Path, rendered: Path, output: Path, reference: Path | None = None):
    """Measure sealed timing against decoded pixels and independent audio evidence.

    RMS cannot identify word boundaries in continuously voiced speech. Such
    words retain a null envelope onset rather than claiming ground truth.
    Pixel detection compares glyph pixels against the matching source frame;
    compression noise is rejected using a 12/255 contrast floor.
    """
    import av
    import cv2
    import numpy as np
    from faster_whisper.audio import decode_audio
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    from PIL import Image, ImageDraw
    from magic_hour_subtitles._2_speech.alignment import _audio_time_offset
    from magic_hour_subtitles._3_creative.creative_plan_io import load_creative_plan
    from magic_hour_subtitles._5_render.renderer import SubtitleRenderer
    from magic_hour_subtitles._0_media.identity import media_sha256

    plan = load_creative_plan(plan_path)
    info, style = plan.execution_video_info, plan.execution_style
    renderer = SubtitleRenderer(info, style)
    states = list(plan.approved_states)
    source_hash = media_sha256(source)
    reference_rows = None
    if reference is not None:
        baseline = json.loads(reference.read_text(encoding='utf-8'))
        if baseline['source_sha256'] != source_hash:
            raise ValueError('Timing reference must use the identical source audio/video')
        reference_rows = baseline['words']
    output.mkdir(parents=True, exist_ok=True)
    audio = decode_audio(str(source), sampling_rate=16000)
    offset = _audio_time_offset(source)
    hop = 80
    samples = audio[:len(audio)//hop*hop].reshape(-1, hop).astype(float)
    db = 20 * np.log10(np.sqrt(np.mean(samples*samples, axis=1)) + 1e-6)
    vad = get_speech_timestamps(audio, VadOptions(min_silence_duration_ms=100, speech_pad_ms=0))
    vad = [dict(start=v['start']/16000+offset, end=v['end']/16000+offset) for v in vad]

    # Frame arrays are reduced before retention; full-resolution glyph masks
    # use the same reduction, keeping landscape audits bounded in memory.
    def small_decode(path):
        with av.open(str(path)) as container:
            return [(float(f.pts*f.time_base), cv2.resize(f.to_ndarray(format='rgb24'),
                    (info.width//2, info.height//2), interpolation=cv2.INTER_AREA))
                    for f in container.decode(video=0)]

    src_frames, out_frames = small_decode(source), small_decode(rendered)
    src_times = np.array([t for t, _ in src_frames])
    frame_step = float(np.median(np.diff([t for t, _ in out_frames])))
    records, tiles = [], []
    previous_end = None
    for caption in plan.captions:
        for text, onset, end in zip(caption.words, caption.word_starts, caption.word_ends):
            matches = [(s, w) for s in states for w in s.rendered_words
                       if abs(w.raw_start-onset) < 1e-5 and abs(w.raw_end-end) < 1e-5]
            if not matches:
                records.append(dict(word=text, plan_start=onset, error='no render state'))
                continue
            first, word = matches[0]
            visible = next(((s, w) for s, w in matches if w.opacity > .01), None)
            opaque = next(((s, w) for s, w in matches if w.opacity >= .5), None)
            mask_image = renderer.render(replace(first, rendered_words=[replace(word, opacity=1.)],
                                                decoration_lines=()))
            rgba = np.asarray(mask_image)
            mask = cv2.resize(rgba[:, :, 3], (info.width//2, info.height//2),
                              interpolation=cv2.INTER_AREA) > 180
            ys, xs = np.nonzero(mask)
            decoded_frame = None
            confidence = 0.
            if len(xs):
                for i, (t, frame) in enumerate(out_frames):
                    if t < first.start-frame_step or t > min(end+.3, first.start+.4):
                        continue
                    si = max(0, np.searchsorted(src_times, t+frame_step/2, side='right')-1)
                    background = src_frames[si][1].astype(float)
                    fade = style.opening_fade_duration_ms
                    if fade is None:
                        fade = 600
                    if fade > 0 and t < fade/1000:
                        background *= t/(fade/1000)
                    # Source reconstruction and H264 differ slightly. Count
                    # spatially coherent changes inside opaque glyph cores.
                    delta = np.max(np.abs(frame.astype(float)-background), axis=2)[mask]
                    confidence = float(np.mean(delta > 12))
                    if t >= first.start-1e-3 and confidence >= .25:
                        decoded_frame = i
                        break
            start = int(round((onset-offset)/.005))
            low = max(0, start-60, int(round((previous_end-offset)/.005)) if previous_end is not None else 0)
            high = min(len(db), start+20)
            envelope = None
            rise = 0.
            if high > start and start-low >= (4 if previous_end is None else 24):
                floor = float(np.percentile(db[low:max(low+1, start-6)], 20))
                peak = float(np.percentile(db[start:high], 90))
                rise = peak-floor
                if rise >= 15:
                    threshold = floor+.3*rise
                    k = min(start, len(db)-1)
                    while k > low and db[k-1] > threshold:
                        k -= 1
                    # A crossing at the search boundary is not an onset.
                    if k > low and db[k] > threshold:
                        envelope = offset+k*.005
            screen = out_frames[decoded_frame][0] if decoded_frame is not None else None
            if reference_rows is not None:
                ref = reference_rows[len(records)]
                if ref['word'].casefold() != text.casefold():
                    raise ValueError('Timing reference transcript differs; cannot pair acoustic probes')
                # Keep independent acoustic markers fixed across the change.
                envelope = ref['envelope_onset']
            nearest_vad = min((v['start'] for v in vad), key=lambda t: abs(t-onset), default=None)
            row = dict(word=text, asr_start=word.asr_start, aligned_start=word.aligned_start,
                       plan_start=onset, state_start=first.start,
                       nonzero_alpha_start=visible[0].start if visible else None,
                       half_opacity_start=opaque[0].start if opaque else None,
                       decoded_frame=decoded_frame, screen_start=screen, pixel_fraction=confidence,
                       envelope_onset=envelope, envelope_rise_db=rise,
                       vad_onset=nearest_vad, envelope_status='clear-rise' if envelope is not None else 'ambiguous',
                       screen_minus_plan_ms=(screen-onset)*1000 if screen is not None else None,
                       screen_minus_envelope_ms=(screen-envelope)*1000 if screen is not None and envelope is not None else None)
            records.append(row)
            previous_end = end
            if envelope is not None and screen is not None and screen-envelope > frame_step:
                image = Image.fromarray(out_frames[decoded_frame][1])
                image.thumbnail((480, 300))
                tile = Image.new('RGB', (480, 330), 'black')
                tile.paste(image, (0, 30))
                ImageDraw.Draw(tile).text((4, 4), f'{text} audio {envelope:.3f}s frame {decoded_frame} {screen:.3f}s', fill='yellow')
                tiles.append(tile)
    delays = [r['screen_minus_plan_ms'] for r in records if r.get('screen_minus_plan_ms') is not None]
    envelope_delays = [r['screen_minus_envelope_ms'] for r in records if r.get('screen_minus_envelope_ms') is not None]
    if reference_rows is not None and len(records) != len(reference_rows):
        raise ValueError('Timing reference word count differs')
    report = dict(plan=str(plan_path.resolve()), source=str(source.resolve()), source_sha256=source_hash,
                  rendered=str(rendered.resolve()), reference=str(reference.resolve()) if reference else None,
                  frame_ms=frame_step*1000, vad=vad, words=records,
                  summary=dict(words=len(records), pixels_detected=len(delays), clear_envelope_words=len(envelope_delays),
                               plan_delay_median_ms=float(np.median(delays)) if delays else None,
                               envelope_delay_median_ms=float(np.median(envelope_delays)) if envelope_delays else None))
    (output/'timing.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    if tiles:
        tiles = tiles[:12]
        sheet = Image.new('RGB', (960, 330*((len(tiles)+1)//2)), 'black')
        for i, tile in enumerate(tiles):
            sheet.paste(tile, ((i%2)*480, (i//2)*330))
        sheet.save(output/'late-frames.png')
    print(json.dumps(report['summary']))
    return report


def diagnose_timing(video_id: str = "tom_holland_social_anxiety_01", style_key: str = "v3"):
    metadata_path = ROOT / "benchmarks" / "metadata" / f"{video_id}_style_{style_key}.json"
    if not metadata_path.exists():
        metadata_path = ROOT / "benchmarks" / "metadata" / f"{video_id}.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata not found for {video_id}")

    data = json.loads(metadata_path.read_text(encoding="utf-8"))
    raw_words = [Word(**{key: value for key, value in w.items()
                         if key in Word.__dataclass_fields__}) for w in data["words"]]

    video_info = VideoInfo(
        width=data["width"],
        height=data["height"],
        fps=data["fps"],
        duration=data["duration"],
    )
    configuration = data.get("configuration", {})
    style_config = StyleConfig(**configuration.get("style", {"caption_style_mode": "dynamic"}))
    layout_config = LayoutConfig(**configuration.get("layout", {"words_per_chunk": 3}))
    resolved_style, resolved_layout = resolve_visual_config(video_info, style_config, layout_config)
    engine = LayoutEngine(video_info, resolved_style, resolved_layout)

    # 1. Chunking
    captions = []
    cursor = 0
    for caption in data.get("captions", []):
        count = caption["word_count"]
        captions.append(Caption(raw_words[cursor:cursor + count]))
        cursor += count
    if not captions:
        captions = chunk_words(raw_words, portrait=video_info.height > video_info.width, phrase_polish=True)
        captions = refine_phrase_boundaries(captions, portrait=video_info.height > video_info.width)

    # 2. Planning
    opening = raw_words[0] if raw_words and (data.get("captions") or [{}])[0].get("hero_word") == raw_words[0].text else None
    plans = analyze_captions(captions, opening_word=opening)

    # 3. State generation with timing calibration
    states = engine.build_dynamic_states(plans)

    # Timing diagnostics from engine
    timing_diags = engine.timing_diagnostics
    timing_summary = engine.get_timing_diagnostics_summary()
    timing_summary["acoustic_alignment_words"] = sum(w.alignment_source == "wav2vec2-ctc" for w in raw_words)

    records = []
    for d in timing_diags:
        records.append({
            "word": d.word,
            "raw_start": d.raw_start,
            "aligned_start": d.aligned_start,
            "desired_visual_start": d.desired_visual_start,
            "actual_visual_start": d.actual_visual_start,
            "effective_delay_ms": d.effective_delay_ms,
            "delay_clamped": d.delay_clamped,
            "reveal_animation_duration": d.reveal_animation_duration,
            "animation_status": d.animation_status,
        })

    return records, timing_summary, plans, states


def main():
    parser = argparse.ArgumentParser(description="Timing diagnostic")
    parser.add_argument("--video-id", default="tom_holland_social_anxiety_01")
    parser.add_argument("--csv", help="Optional CSV output path")
    parser.add_argument('--plan', type=Path, help='Audit a sealed production plan')
    parser.add_argument('--source', type=Path, help='Matching source video')
    parser.add_argument('--rendered', type=Path, help='Encoded caption video')
    parser.add_argument('--output', type=Path, help='Ignored evidence directory')
    parser.add_argument('--reference', type=Path, help='Baseline timing.json with fixed acoustic probes')
    args = parser.parse_args()

    if args.plan:
        if not all((args.source, args.rendered, args.output)):
            parser.error('--plan requires --source, --rendered and --output')
        audit_plan(args.plan, args.source, args.rendered, args.output, args.reference)
        return

    records, summary, plans, states = diagnose_timing(args.video_id)

    print(f"\n================================================================================")
    print(f"WORD REVEAL TIMING CALIBRATION DIAGNOSTIC: {args.video_id}")
    print(f"================================================================================")
    print(f"{'Word':<16} {'Raw Start':<11} {'Desired':<11} {'Actual':<11} {'Delay (ms)':<12} {'Clamped':<9} {'Anim Dur (s)':<14} {'Anim Status':<12}")
    print("-" * 92)

    for r in records:
        clamped_str = "YES" if r["delay_clamped"] else "no"
        print(f"{r['word']:<16} {r['raw_start']:<11.3f} {r['desired_visual_start']:<11.3f} {r['actual_visual_start']:<11.3f} {r['effective_delay_ms']:<+12.1f} {clamped_str:<9} {r['reveal_animation_duration']:<14.4f} {r['animation_status']:<12}")

    print("=" * 92)
    print(f"AGGREGATE TIMING SUMMARY:")
    print(f"  Timing Architecture:         Speech-Anchored Reveal (Aligned Acoustic Onset + Offset)")
    print(f"  Acoustic-aligned Words:      {summary.get('acoustic_alignment_words', 0)} (remaining words use ASR estimates)")
    print(f"  Perceptual Offset Target:    {summary.get('requested_delay_ms', 0)} ms")
    print(f"  Total Words:                 {summary.get('total_words', len(records))}")
    print(f"  Mean Visual Offset:          {summary.get('mean_visual_offset_ms', 0):.2f} ms")
    print(f"  Median Visual Offset:        {summary.get('median_visual_offset_ms', 0):.2f} ms")
    print(f"  95th Percentile Offset:      {summary.get('p95_visual_offset_ms', 0):.2f} ms")
    print(f"  Words Before Aligned Onset:  {summary.get('words_before_onset', 0)}  (TARGET: 0)")
    print(f"  Pauses > 200ms Preserved:    {summary.get('pauses_preserved', 0)} / {summary.get('total_pauses_gt_200', 0)} ({summary.get('pct_pauses_preserved', 100):.1f}%)")
    print(f"  Timing Clamps:               {summary.get('num_timing_clamps', 0)} ({summary.get('pct_clamped', 0):.1f}%, mean clamp {summary.get('mean_clamp_amount_ms', 0):.2f} ms)")
    print(f"  Animations Full:             {summary.get('num_animations_full', 0)}")
    print(f"  Animations Shortened:        {summary.get('num_animations_shortened', 0)}")
    print(f"  Animations Skipped:          {summary.get('num_animations_skipped', 0)}")
    print("=" * 92)

    print(f"\n================================================================================")
    print(f"HERO / HIGHLIGHT WORD SELECTION DIAGNOSTIC: {args.video_id}")
    print(f"================================================================================")
    hero_count = 0
    for idx, plan in enumerate(plans):
        text = " ".join(w.text for w in plan.caption.words)
        if plan.dynamic_hero_index is not None:
            hero_count += 1
            hero_word = plan.caption.words[plan.dynamic_hero_index].text
            print(f"{idx + 1:2d}. {text:<34} -> HERO: {hero_word:<14} (score {plan.hero_score:4.1f}) [{plan.hero_reason}]")
        else:
            print(f"{idx + 1:2d}. {text:<34} -> NO HERO: {'':<12} (score {plan.hero_score:4.1f}) [{plan.hero_reason}]")

    density = (hero_count / len(plans) * 100) if plans else 0.0
    print("=" * 92)
    print(f"HIGHLIGHT DENSITY SUMMARY:")
    print(f"  Total Captions:              {len(plans)}")
    print(f"  Captions with Hero Word:     {hero_count}")
    print(f"  Highlight Density:           {density:.1f}%")
    print("=" * 92)

    if args.csv:
        csv_path = Path(args.csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=records[0].keys())
            writer.writeheader()
            writer.writerows(records)
        print(f"\nWrote CSV to {csv_path}")


if __name__ == "__main__":
    main()
