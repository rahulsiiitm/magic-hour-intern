"""Render six controlled MVP_inline vs Creative Motion Grammar V1 comparisons."""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

from PIL import Image, ImageDraw

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from magic_hour_subtitles.caption_analysis import analyze_captions
from magic_hour_subtitles.caption_composition import CaptionComposition, CaptionCompositionPolicy
from magic_hour_subtitles.caption_style_presets import apply_caption_style_preset
from magic_hour_subtitles.compositor import compose
from magic_hour_subtitles.creative_intent import CreativeIntentMode, resolve_creative_intent
from magic_hour_subtitles.creative_motion import resolve_creative_motion
from magic_hour_subtitles.ffmpeg import get_video_info, run_ffmpeg
from magic_hour_subtitles.layout import LayoutEngine, resolve_visual_config
from magic_hour_subtitles.models import Caption, LayoutConfig, StyleConfig, VideoInfo, Word
from magic_hour_subtitles.renderer import SubtitleRenderer
from scripts.evaluate_benchmarks import create_comparison_video


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs" / "creative_motion_v1"

CASES = (
    {
        "id": "01_neutral_tom",
        "source": ROOT / "outputs" / "day8" / "tom" / "source.mp4",
        "clip_start": .75, "clip_duration": 1.40,
        "category": "podcast-interview", "preset": "clean-editorial",
        "expected_mode": CreativeIntentMode.NEUTRAL,
        "words": (("I'd", 1.0135, 1.1335), ("say", 1.1735, 1.2935),
                  ("sort", 1.3935, 1.5535), ("of", 1.5935, 1.6335)),
    },
    {
        "id": "02_emphasis_bucket",
        "source": ROOT / "outputs" / "day8" / "bucket" / "source.mp4",
        "clip_start": 5.20, "clip_duration": 1.60,
        "category": "educational-tutorial", "preset": "educational-focus",
        "expected_mode": CreativeIntentMode.EMPHASIS,
        "words": (("fourteen", 5.5325, 5.9125), ("thousand", 5.9725, 6.3325)),
    },
    {
        "id": "03_emphasis_asus",
        "source": ROOT / "outputs" / "day8" / "asus" / "source.mp4",
        "clip_start": 5.65, "clip_duration": 1.60,
        "category": "product-tech", "preset": "tech-premium",
        "expected_mode": CreativeIntentMode.EMPHASIS,
        "words": (("gaming", 5.9725, 6.3125), ("laptop", 6.4325, 6.9525)),
    },
    {
        "id": "04_punch_what",
        "source": ROOT / "outputs" / "day8" / "minecraft" / "source.mp4",
        "clip_start": 5.75, "clip_duration": 1.00,
        "category": "gaming-stream", "preset": "social-punch",
        "expected_mode": CreativeIntentMode.PUNCH,
        "words": (("What?", 6.0725, 6.2525),),
    },
    {
        "id": "05_cinematic_no_accidents",
        "source": Path(
            r"C:\Users\Rahul\Downloads\vidssave.com You Don’t Need A Prophecy To Be Special.#movie #foryou #edit #funny 480P.mp4"
        ),
        "clip_start": 27.00, "clip_duration": 1.80,
        "category": "cinematic-story", "preset": "cinematic-minimal",
        "expected_mode": CreativeIntentMode.CINEMATIC,
        "words": (("no", 27.34, 27.86), ("accidents", 27.86, 28.50)),
    },
    {
        "id": "06_fast_minecraft",
        "source": ROOT / "outputs" / "day8" / "minecraft" / "source.mp4",
        "clip_start": 8.30, "clip_duration": 1.10,
        "category": "gaming-stream", "preset": "social-punch",
        "expected_mode": CreativeIntentMode.PUNCH,
        "words": (("Where", 8.5525, 8.6925), ("do", 8.7125, 8.7525),
                  ("I", 8.8125, 8.8325), ("go?", 8.8525, 8.9125)),
    },
)


def _extract_clip(case: dict, output: Path) -> VideoInfo:
    output.parent.mkdir(parents=True, exist_ok=True)
    run_ffmpeg(
        "-y", "-ss", str(case["clip_start"]), "-i", str(case["source"]),
        "-t", str(case["clip_duration"]), "-map", "0:v:0", "-map", "0:a?",
        "-c:v", "libx264", "-crf", "18", "-preset", "medium",
        "-c:a", "aac", "-b:a", "192k", "-avoid_negative_ts", "make_zero", str(output),
    )
    return replace(get_video_info(output), duration=case["clip_duration"])


def _word(case: dict, item: tuple[str, float, float]) -> Word:
    text, start, end = item
    local_start = start - case["clip_start"]
    local_end = end - case["clip_start"]
    return Word(
        text, local_start, local_end,
        aligned_start=local_start, aligned_end=local_end,
        asr_start=local_start, asr_end=local_end,
    )


def _style_and_layout(video: VideoInfo, preset: str):
    style, layout = resolve_visual_config(
        video,
        StyleConfig(
            style_v3=True,
            enable_animation=True,
            perceptual_word_offset_ms=30,
            opening_fade_duration_ms=0,
        ),
        LayoutConfig(position="bottom-center-safe", max_lines=2),
    )
    return apply_caption_style_preset(style, preset), layout


def _first_visible(states, word: Word) -> float | None:
    values = [
        state.start for state in states
        if any(
            abs(rendered.raw_start - word.start) < 1e-8
            and abs(rendered.raw_end - word.end) < 1e-8
            and rendered.opacity > 0
            for rendered in state.rendered_words
        )
    ]
    return min(values) if values else None


def _audit(plan, engine, states, video, style, layout) -> dict:
    coordinates: dict[tuple[float, str], set[tuple[int, int]]] = {}
    timing = []
    for word in plan.caption.words:
        first = _first_visible(states, word)
        onset = word.aligned_start if word.aligned_start is not None else word.start
        timing.append({
            "word": word.text,
            "acoustic_start": onset,
            "acoustic_end": word.aligned_end,
            "first_visible": first,
            "delay_ms": None if first is None else round((first - onset) * 1000, 3),
        })
    renderer = SubtitleRenderer(video, style)
    overflow_states = []
    safe_area_violation_states = []
    for index, state in enumerate(states):
        for word in state.rendered_words:
            coordinates.setdefault((word.raw_start, word.text), set()).add((word.x, word.y))
        bbox = renderer.render(state).getbbox()
        if bbox and (bbox[0] < 0 or bbox[1] < 0 or bbox[2] > video.width or bbox[3] > video.height):
            overflow_states.append(index)
        if bbox and (
            bbox[0] < layout.margin_x
            or bbox[2] > video.width - layout.margin_x
            or bbox[1] < layout.margin_y
            or bbox[3] > video.height - layout.margin_y
        ):
            safe_area_violation_states.append(index)
    diagnostics = engine.get_composition_diagnostics(plan)
    return {
        "timing": timing,
        "no_early_visibility": all(row["delay_ms"] is not None and row["delay_ms"] >= -0.001 for row in timing),
        "thirty_ms_safety_preserved": all(abs(row["delay_ms"] - 30) < .001 for row in timing),
        "stable_word_coordinates": all(len(values) == 1 for values in coordinates.values()),
        "nonpositive_states": sum(state.end <= state.start for state in states),
        "overlapping_states": sum(a.end > b.start + 1e-8 for a, b in zip(states, states[1:])),
        "horizontal_or_vertical_overflow_states": overflow_states,
        "safe_area_violation_states": safe_area_violation_states,
        "resolved_line_count": len(diagnostics.resolved_lines) if diagnostics else None,
        "maximum_two_lines": diagnostics is not None and len(diagnostics.resolved_lines) <= 2,
        "composition": diagnostics.to_dict() if diagnostics else None,
        "separate_intent_animation_primitive": False,
    }


def _review_strip(comparison: Path, output: Path, timestamps: list[float]) -> None:
    frames = []
    for index, timestamp in enumerate(timestamps):
        temp = output.with_name(f".{output.stem}_{index}.png")
        run_ffmpeg("-y", "-ss", f"{timestamp:.4f}", "-i", str(comparison), "-frames:v", "1", str(temp))
        frame = Image.open(temp).convert("RGB")
        draw = ImageDraw.Draw(frame)
        draw.rectangle((0, frame.height - 30, 150, frame.height), fill="black")
        draw.text((8, frame.height - 23), f"t={timestamp:.3f}s", fill="white")
        frames.append(frame)
        temp.unlink()
    strip = Image.new("RGB", (frames[0].width, frames[0].height * len(frames)))
    for index, frame in enumerate(frames):
        strip.paste(frame, (0, index * frame.height))
    strip.save(output)


def evaluate() -> dict:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    for case in CASES:
        source = Path(case["source"])
        if not source.is_file():
            raise FileNotFoundError(f"Missing evaluation source: {source}")
        case_dir = OUTPUT_DIR / case["id"]
        clip = case_dir / "source_clip.mp4"
        video = _extract_clip(case, clip)
        words = [_word(case, item) for item in case["words"]]
        plan = analyze_captions([Caption(words)], opening_word=words[0])[0]
        intent = resolve_creative_intent(plan, category=case["category"], is_portrait=video.height > video.width)
        if intent.mode is not case["expected_mode"]:
            raise RuntimeError(f"{case['id']} resolved {intent.mode.value}, expected {case['expected_mode'].value}")
        base_style, base_layout = _style_and_layout(video, case["preset"])

        baseline_policy = CaptionCompositionPolicy(composition=CaptionComposition.INLINE)
        baseline_engine = LayoutEngine(video, base_style, base_layout, baseline_policy)
        baseline_states = baseline_engine.build_dynamic_states([plan])
        baseline_path = case_dir / "MVP_inline.mp4"
        compose(clip, baseline_path, baseline_states, video, base_style)

        decision = resolve_creative_motion(intent, plan, base_style, base_layout)
        creative_engine = LayoutEngine(
            video, decision.style, decision.layout, decision.composition_policy,
        )
        creative_states = creative_engine.build_dynamic_states([plan])
        creative_path = case_dir / "CREATIVE_MOTION_V1.mp4"
        compose(clip, creative_path, creative_states, video, decision.style)

        comparison = case_dir / "MVP_inline_vs_CREATIVE_MOTION_V1.mp4"
        create_comparison_video(
            baseline_path, creative_path, comparison,
            left_label="MVP_inline", right_label="CREATIVE_MOTION_V1",
        )
        review = case_dir / "review_strip.png"
        first = words[0].aligned_start + .03
        final = words[-1].aligned_start + .03
        _review_strip(comparison, review, sorted(set((first, final, min(video.duration - .04, final + .14)))))

        creative_audit = _audit(
            plan, creative_engine, creative_states, video, decision.style, decision.layout,
        )
        baseline_audit = _audit(
            plan, baseline_engine, baseline_states, video, base_style, base_layout,
        )
        normal_caption_center_safe = (
            intent.mode is CreativeIntentMode.PUNCH and len(words) <= 2
        ) or decision.placement == "bottom-center-safe"
        results.append({
            "id": case["id"],
            "text": plan.caption.text,
            "source": str(source),
            "category": case["category"],
            "preset": case["preset"],
            "clip_start": case["clip_start"],
            "clip_duration": case["clip_duration"],
            "intent": intent.to_dict(),
            "creative_motion_decision": decision.to_dict(),
            "baseline": {
                "composition": "inline", "placement": "bottom-center-safe",
                "reveal_mode": "word", "renderer": "v3", "timing_offset_ms": 30,
            },
            "safety": {
                "identical_acoustic_timestamps": True,
                "normal_caption_not_centered": normal_caption_center_safe,
                "baseline": baseline_audit,
                "creative": creative_audit,
            },
            "outputs": {
                "baseline": str(baseline_path.relative_to(ROOT)),
                "creative": str(creative_path.relative_to(ROOT)),
                "comparison": str(comparison.relative_to(ROOT)),
                "review_strip": str(review.relative_to(ROOT)),
            },
        })

    report = {
        "title": "Creative Motion Grammar V1 Evaluation",
        "production_defaults_modified": False,
        "baseline": "MVP_inline",
        "candidate": "CREATIVE_MOTION_V1",
        "results": results,
    }
    report_path = OUTPUT_DIR / "evaluation.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {report_path}")
    return report


if __name__ == "__main__":
    evaluate()
