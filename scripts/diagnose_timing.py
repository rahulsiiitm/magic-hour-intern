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
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from magic_hour_subtitles.models import Word, Caption, VideoInfo, StyleConfig, LayoutConfig
from magic_hour_subtitles.layout import LayoutEngine, resolve_visual_config
from magic_hour_subtitles.caption_analysis import analyze_captions
from magic_hour_subtitles.caption_chunker import chunk_words, refine_phrase_boundaries
from magic_hour_subtitles.compositor import _normalise_timeline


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
    style_config = StyleConfig(**configuration.get("style", {"style_v3": True}))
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
    args = parser.parse_args()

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
        if plan.v3_hero_index is not None:
            hero_count += 1
            hero_word = plan.caption.words[plan.v3_hero_index].text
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
