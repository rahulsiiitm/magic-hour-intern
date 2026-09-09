"""Render controlled WORD vs PHRASE_ACCUMULATE comparisons.

This is an evaluation-only Creative Direction V1 entry point.  Each pair uses
the same aligned words, V3 style, semantic span, typography, composition, and
source clip; only ``CaptionCompositionPolicy.phrase_accumulate`` changes.
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

from PIL import Image, ImageDraw

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from magic_hour_subtitles.caption_analysis import analyze_captions
from magic_hour_subtitles.caption_style_presets import apply_caption_style_preset
from magic_hour_subtitles.compositor import compose
from magic_hour_subtitles.creative_intent import RevealMode, resolve_creative_intent
from magic_hour_subtitles.ffmpeg import get_video_info, run_ffmpeg
from magic_hour_subtitles.layout import LayoutEngine, resolve_visual_config
from magic_hour_subtitles.models import Caption, LayoutConfig, StyleConfig, VideoInfo, Word
from scripts.evaluate_benchmarks import create_comparison_video


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs" / "phrase_accumulation"

CASES = (
    {
        "id": "bucket_fourteen_thousand",
        "source": ROOT / "benchmarks" / "inputs" / "bucket_wheel_excavator_01.mp4",
        "clip_start": 4.70,
        "clip_duration": 2.20,
        "category": "educational-tutorial",
        "preset": "educational-focus",
        "words": (("fourteen", 5.5325, 5.9125), ("thousand", 5.9725, 6.3325)),
    },
    {
        "id": "asus_gaming_laptop",
        "source": ROOT / "benchmarks" / "inputs" / "asus_product_tech.mp4",
        "clip_start": 5.55,
        "clip_duration": 1.80,
        "category": "product-tech",
        "preset": "tech-premium",
        "words": (("gaming", 5.9725, 6.3125), ("laptop", 6.4325, 6.9525)),
    },
    {
        "id": "cinematic_no_accidents",
        "source": Path(
            r"C:\Users\Rahul\Downloads\vidssave.com You Don’t Need A Prophecy To Be Special.#movie #foryou #edit #funny 480P.mp4"
        ),
        "clip_start": 27.00,
        "clip_duration": 1.90,
        "category": "cinematic-story",
        "preset": "cinematic-minimal",
        "words": (("no", 27.34, 27.86), ("accidents", 27.86, 28.50)),
    },
)


def _extract_clip(source: Path, output: Path, start: float, duration: float) -> VideoInfo:
    output.parent.mkdir(parents=True, exist_ok=True)
    run_ffmpeg(
        "-y", "-ss", f"{start:.4f}", "-i", str(source), "-t", f"{duration:.4f}",
        "-map", "0:v:0", "-map", "0:a?", "-c:v", "libx264", "-preset", "medium",
        "-crf", "18", "-c:a", "aac", "-b:a", "192k", "-avoid_negative_ts", "make_zero",
        str(output),
    )
    probed = get_video_info(output)
    return replace(probed, duration=duration)


def _build(case: dict, video: VideoInfo, phrase_accumulate: bool):
    words = [
        Word(
            text=text,
            start=start - case["clip_start"],
            end=end - case["clip_start"],
            aligned_start=start - case["clip_start"],
            aligned_end=end - case["clip_start"],
        )
        for text, start, end in case["words"]
    ]
    plan = analyze_captions([Caption(words)], opening_word=words[0])[0]
    intent = resolve_creative_intent(
        plan,
        category=case["category"],
        is_portrait=video.height > video.width,
    )
    if intent.reveal_mode is not RevealMode.PHRASE_ACCUMULATE or len(intent.emphasis_span) < 2:
        raise RuntimeError(f"{case['id']} did not resolve to a semantic phrase: {intent.to_dict()}")

    style, layout = resolve_visual_config(
        video,
        StyleConfig(
            style_v3=True,
            enable_animation=True,
            perceptual_word_offset_ms=30,
        ),
        LayoutConfig(position="bottom-center-safe", max_lines=2),
    )
    # Match pipeline ordering: resolve V3 responsive sizing before applying a
    # preset multiplier, then let Creative Direction adjust that concrete style.
    style = apply_caption_style_preset(style, case["preset"])
    style = intent.apply_to_style(style)
    policy = replace(intent.to_composition_policy(), phrase_accumulate=phrase_accumulate)
    engine = LayoutEngine(video, style, layout, composition_policy=policy)
    states = engine.build_dynamic_states([plan])
    return words, plan, intent, style, layout, policy, engine, states


def _first_visible(states, raw_start: float) -> float:
    return next(
        state.start
        for state in states
        if any(abs(word.raw_start - raw_start) < 1e-8 for word in state.rendered_words)
    )


def _state_at(states, timestamp: float):
    return next((state for state in states if state.start <= timestamp < state.end), states[-1])


def _extract_review_strip(comparison: Path, output: Path, timestamps: list[float]) -> None:
    frames = []
    for index, timestamp in enumerate(timestamps):
        frame_path = output.with_name(f".{output.stem}_{index}.png")
        run_ffmpeg(
            "-y", "-ss", f"{timestamp:.4f}", "-i", str(comparison),
            "-frames:v", "1", str(frame_path),
        )
        frame = Image.open(frame_path).convert("RGB")
        draw = ImageDraw.Draw(frame)
        draw.rectangle((0, frame.height - 34, 180, frame.height), fill=(0, 0, 0))
        draw.text((10, frame.height - 26), f"t={timestamp:.3f}s", fill=(255, 255, 255))
        frames.append(frame)
        frame_path.unlink()
    strip = Image.new("RGB", (max(frame.width for frame in frames), sum(frame.height for frame in frames)))
    y = 0
    for frame in frames:
        strip.paste(frame, (0, y))
        y += frame.height
    strip.save(output)


def evaluate() -> dict:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    for case in CASES:
        source = Path(case["source"])
        if not source.is_file():
            raise FileNotFoundError(f"Evaluation source is missing: {source}")
        case_dir = OUTPUT_DIR / case["id"]
        clip = case_dir / "source_clip.mp4"
        video = _extract_clip(source, clip, case["clip_start"], case["clip_duration"])

        variants = {}
        built = {}
        for name, accumulate in (("word", False), ("phrase_accumulate", True)):
            words, plan, intent, style, layout, policy, engine, states = _build(case, video, accumulate)
            output = case_dir / f"{name}.mp4"
            compose(clip, output, states, video, style)
            built[name] = (words, plan, intent, style, layout, policy, engine, states)
            variants[name] = output

        comparison = case_dir / "word_vs_phrase_accumulate.mp4"
        create_comparison_video(
            variants["word"], variants["phrase_accumulate"], comparison,
            left_label="WORD", right_label="PHRASE_ACCUMULATE",
        )

        words, plan, intent, style, layout, policy, candidate_engine, candidate_states = built["phrase_accumulate"]
        baseline_states = built["word"][-1]
        reveal_times = [_first_visible(candidate_states, word.start) for word in words]
        baseline_reveal_times = [_first_visible(baseline_states, word.start) for word in words]
        final_onset = reveal_times[-1]
        review_times = [reveal_times[0], final_onset, final_onset + .07, final_onset + .16]
        review_strip = case_dir / "review_strip.png"
        _extract_review_strip(comparison, review_strip, review_times)

        candidate_final_state = _state_at(candidate_states, final_onset)
        baseline_final_state = _state_at(baseline_states, final_onset)
        candidate_scales = [round(word.scale, 5) for word in candidate_final_state.rendered_words]
        baseline_scales = [round(word.scale, 5) for word in baseline_final_state.rendered_words]
        diagnostics = candidate_engine.get_composition_diagnostics(plan)
        results.append({
            "id": case["id"],
            "phrase": " ".join(text for text, _start, _end in case["words"]),
            "source": str(source),
            "clip_start": case["clip_start"],
            "clip_duration": case["clip_duration"],
            "category": case["category"],
            "preset": case["preset"],
            "intent": intent.to_dict(),
            "controlled_delta": {"word": False, "phrase_accumulate": True},
            "acoustic_words": [
                {
                    "text": word.text,
                    "aligned_start": word.aligned_start,
                    "aligned_end": word.aligned_end,
                    "visual_reveal": reveal,
                }
                for word, reveal in zip(words, reveal_times)
            ],
            "diagnostics": {
                "candidate_matches_word_reveal_times": reveal_times == baseline_reveal_times,
                "safety_offset_ms": 30,
                "no_early_visibility": all(
                    reveal >= (word.aligned_start or word.start) + .03 - 1e-8
                    for word, reveal in zip(words, reveal_times)
                ),
                "candidate_scale_at_final_onset": candidate_scales,
                "word_scale_at_final_onset": baseline_scales,
                "composition": diagnostics.to_dict() if diagnostics else None,
                "max_lines": layout.max_lines,
            },
            "outputs": {
                "word": str(variants["word"].relative_to(ROOT)),
                "phrase_accumulate": str(variants["phrase_accumulate"].relative_to(ROOT)),
                "comparison": str(comparison.relative_to(ROOT)),
                "review_strip": str(review_strip.relative_to(ROOT)),
            },
        })

    report = {
        "title": "Speech-Safe Phrase Accumulation Evaluation",
        "production_defaults_modified": False,
        "isolated_variable": "CaptionCompositionPolicy.phrase_accumulate",
        "results": results,
    }
    report_path = OUTPUT_DIR / "evaluation.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {report_path}")
    return report


if __name__ == "__main__":
    evaluate()
