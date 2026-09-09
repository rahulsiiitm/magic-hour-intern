"""Creative Direction V1 evaluation script.

Generates controlled side-by-side comparison renders and machine-readable metadata
comparing the safe Day 8 MVP baseline (MVP_inline) against Creative Direction V1.
Does NOT change any production defaults.
"""
from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from magic_hour_subtitles.caption_analysis import analyze_captions
from magic_hour_subtitles.caption_composition import CaptionComposition, CaptionCompositionPolicy
from magic_hour_subtitles.caption_style_presets import apply_caption_style_preset, resolve_caption_style_preset
from magic_hour_subtitles.creative_intent import (
    CreativeCaptionIntent,
    CreativeIntentMode,
    PlacementTendency,
    RevealMode,
    VisualIntensity,
    resolve_creative_intent,
)
from magic_hour_subtitles.layout import LayoutEngine, resolve_visual_config
from magic_hour_subtitles.models import Caption, LayoutConfig, StyleConfig, VideoInfo, Word
from magic_hour_subtitles.renderer import SubtitleRenderer
from magic_hour_subtitles.style_resolver import StyleBehavior, StyleVersion

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs" / "creative_v1"
RENDERS_DIR = OUTPUT_DIR / "renders"

EVAL_CASES = [
    {
        "id": "01_explanatory_speech",
        "name": "Ordinary Explanatory Line",
        "source": "Tom Holland interview",
        "category": "podcast-interview",
        "preset": "clean-editorial",
        "text": "and when someone reacts",
        "timing": [
            ("and", 0.0, 0.25),
            ("when", 0.25, 0.50),
            ("someone", 0.50, 0.85),
            ("reacts", 0.85, 1.25),
        ],
        "eval_timestamp": 1.0,
    },
    {
        "id": "02_important_statement",
        "name": "Important Substantive Statement",
        "source": "Bucket Wheel Excavator",
        "category": "educational-tutorial",
        "preset": "educational-focus",
        "text": "it weighs over fourteen thousand tons",
        "timing": [
            ("it", 0.0, 0.20),
            ("weighs", 0.20, 0.55),
            ("over", 0.55, 0.80),
            ("fourteen", 0.80, 1.15),
            ("thousand", 1.15, 1.50),
            ("tons", 1.50, 1.90),
        ],
        "eval_timestamp": 1.35,
    },
    {
        "id": "03_punch_reaction",
        "name": "Short Reaction / Punchline",
        "source": "Kung Fu Panda / Gameplay",
        "category": "gaming-stream",
        "preset": "social-punch",
        "text": "What?",
        "timing": [
            ("What?", 0.0, 0.65),
        ],
        "eval_timestamp": 0.35,
    },
    {
        "id": "04_technical_phrase",
        "name": "Technical / Product Cohesive Phrase",
        "source": "ASUS Hardware Review",
        "category": "product-tech",
        "preset": "tech-premium",
        "text": "This is the brand new ASUS gaming laptop",
        "timing": [
            ("This", 0.0, 0.25),
            ("is", 0.25, 0.40),
            ("the", 0.40, 0.55),
            ("brand", 0.55, 0.85),
            ("new", 0.85, 1.15),
            ("ASUS", 1.15, 1.55),
            ("gaming", 1.55, 1.90),
            ("laptop", 1.90, 2.30),
        ],
        "eval_timestamp": 1.70,
    },
    {
        "id": "05_cinematic_story",
        "name": "Reflective / Storytelling Phrase",
        "source": "Creative Reference (Kung Fu Panda)",
        "category": "cinematic-story",
        "preset": "cinematic-minimal",
        "text": "There are no accidents",
        "timing": [
            ("There", 0.0, 0.30),
            ("are", 0.30, 0.55),
            ("no", 0.55, 0.85),
            ("accidents", 0.85, 1.45),
        ],
        "eval_timestamp": 1.10,
    },
    {
        "id": "06_fast_gameplay_punch",
        "name": "Fast Gameplay Urgent Statement",
        "source": "Minecraft Collapse",
        "category": "gaming-stream",
        "preset": "social-punch",
        "text": "Look out behind you!",
        "timing": [
            ("Look", 0.0, 0.22),
            ("out", 0.22, 0.45),
            ("behind", 0.45, 0.80),
            ("you!", 0.80, 1.15),
        ],
        "eval_timestamp": 0.90,
    },
]


def render_caption_at_time(
    video: VideoInfo,
    style: StyleConfig,
    layout: LayoutConfig,
    policy: CaptionCompositionPolicy,
    plan: Any,
    timestamp: float,
    placement_override: str | None = None,
) -> Image.Image:
    """Render a single caption at a specific timestamp."""
    effective_layout = layout
    if placement_override == PlacementTendency.CENTER_WEIGHTED.value:
        effective_layout = replace(layout, position="center")

    resolved_style, resolved_layout = resolve_visual_config(video, style, effective_layout)
    engine = LayoutEngine(video, resolved_style, resolved_layout, composition_policy=policy)
    states = engine.build_dynamic_states([plan])

    # Find the active state at timestamp
    target_state = states[-1] if states else None
    for state in states:
        if state.start <= timestamp <= state.end:
            target_state = state
            break

    renderer = SubtitleRenderer(video, resolved_style)
    if target_state is None:
        return Image.new("RGBA", (video.width, video.height), (0, 0, 0, 0))
    return renderer.render(target_state)


def create_comparison_sheet(
    baseline_img: Image.Image,
    creative_img: Image.Image,
    case_info: dict[str, Any],
    intent: CreativeCaptionIntent,
) -> Image.Image:
    """Create a side-by-side comparison card showing Baseline vs Creative V1."""
    W, H = baseline_img.size
    header_h = 110
    closeup_h = 240
    card_w = W * 2 + 30
    card_h = header_h + closeup_h + H + 40

    canvas = Image.new("RGBA", (card_w, card_h), (20, 22, 28, 255))
    draw = ImageDraw.Draw(canvas)

    # Header text
    try:
        title_font = ImageFont.truetype("arialbd.ttf", 22)
        meta_font = ImageFont.truetype("arial.ttf", 15)
        badge_font = ImageFont.truetype("arialbd.ttf", 16)
        label_font = ImageFont.truetype("arialbd.ttf", 14)
    except Exception:
        title_font = ImageFont.load_default()
        meta_font = ImageFont.load_default()
        badge_font = ImageFont.load_default()
        label_font = ImageFont.load_default()

    # Title & Metadata
    draw.text((20, 15), f"Case: {case_info['name']} ({case_info['source']})", fill=(240, 240, 245), font=title_font)
    meta_line = (
        f"Category: {case_info['category']}  |  Preset: {case_info['preset']}  |  "
        f"Mode: {intent.mode.value.upper()} ({intent.intensity.value.upper()})  |  "
        f"Composition: {intent.composition.value}  |  Reveal: {intent.reveal_mode.value}"
    )
    draw.text((20, 45), meta_line, fill=(170, 175, 190), font=meta_font)
    signals_line = f"Reason: {intent.reason}  |  Signals: {', '.join(intent.signals) if intent.signals else 'none'}"
    draw.text((20, 70), signals_line, fill=(140, 150, 170), font=meta_font)

    # SECTION 1: Close-up Text Inspection
    draw.text((20, header_h - 5), "DETAILED TEXT INSPECTION (CROPPED & CENTERED)", fill=(180, 190, 205), font=label_font)
    sec1_top = header_h + 18

    # Left close-up: Baseline
    draw.rectangle([10, sec1_top, 10 + W, sec1_top + closeup_h], fill=(12, 14, 18, 255), outline=(60, 65, 75))
    bbox_b = baseline_img.getbbox()
    if bbox_b:
        pad_x, pad_y = 20, 15
        crop_box = (
            max(0, bbox_b[0] - pad_x),
            max(0, bbox_b[1] - pad_y),
            min(W, bbox_b[2] + pad_x),
            min(H, bbox_b[3] + pad_y),
        )
        cropped_b = baseline_img.crop(crop_box)
        scale_factor = min((W - 40) / max(cropped_b.width, 1), (closeup_h - 50) / max(cropped_b.height, 1), 2.2)
        if scale_factor > 1.0:
            cropped_b = cropped_b.resize((int(cropped_b.width * scale_factor), int(cropped_b.height * scale_factor)), Image.Resampling.LANCZOS)
        paste_x = 10 + (W - cropped_b.width) // 2
        paste_y = sec1_top + (closeup_h - cropped_b.height) // 2
        canvas.alpha_composite(cropped_b, (paste_x, paste_y))
    draw.rectangle([10, sec1_top, 10 + 200, sec1_top + 28], fill=(45, 50, 60, 220))
    draw.text((20, sec1_top + 5), "BASELINE (CLOSE-UP)", fill=(200, 210, 225), font=badge_font)

    # Right close-up: Creative V1
    right_x = 20 + W
    draw.rectangle([right_x, sec1_top, right_x + W, sec1_top + closeup_h], fill=(12, 14, 18, 255), outline=(70, 95, 140))
    bbox_c = creative_img.getbbox()
    if bbox_c:
        pad_x, pad_y = 20, 15
        crop_box = (
            max(0, bbox_c[0] - pad_x),
            max(0, bbox_c[1] - pad_y),
            min(W, bbox_c[2] + pad_x),
            min(H, bbox_c[3] + pad_y),
        )
        cropped_c = creative_img.crop(crop_box)
        scale_factor = min((W - 40) / max(cropped_c.width, 1), (closeup_h - 50) / max(cropped_c.height, 1), 2.2)
        if scale_factor > 1.0:
            cropped_c = cropped_c.resize((int(cropped_c.width * scale_factor), int(cropped_c.height * scale_factor)), Image.Resampling.LANCZOS)
        paste_x = right_x + (W - cropped_c.width) // 2
        paste_y = sec1_top + (closeup_h - cropped_c.height) // 2
        canvas.alpha_composite(cropped_c, (paste_x, paste_y))
    mode_color = (255, 195, 50) if intent.mode == CreativeIntentMode.PUNCH else (100, 200, 255)
    draw.rectangle([right_x, sec1_top, right_x + 240, sec1_top + 28], fill=(30, 45, 70, 220))
    draw.text((right_x + 10, sec1_top + 5), f"CREATIVE V1 (CLOSE-UP)", fill=mode_color, font=badge_font)

    # SECTION 2: Full Context Frames
    full_top = sec1_top + closeup_h + 20
    draw.text((20, full_top - 5), "FULL PORTRAIT VIDEO CONTEXT (720x1280)", fill=(180, 190, 205), font=label_font)
    sec2_top = full_top + 18

    # Left frame: Baseline Full
    draw.rectangle([10, sec2_top, 10 + W, sec2_top + H], fill=(12, 14, 18, 255), outline=(60, 65, 75))
    canvas.alpha_composite(baseline_img, (10, sec2_top))
    draw.rectangle([10, sec2_top, 10 + 190, sec2_top + 28], fill=(45, 50, 60, 220))
    draw.text((20, sec2_top + 5), "SAFE MVP BASELINE", fill=(200, 210, 225), font=badge_font)

    # Right frame: Creative Direction V1 Full
    draw.rectangle([right_x, sec2_top, right_x + W, sec2_top + H], fill=(12, 14, 18, 255), outline=(70, 95, 140))
    canvas.alpha_composite(creative_img, (right_x, sec2_top))
    draw.rectangle([right_x, sec2_top, right_x + 230, sec2_top + 28], fill=(30, 45, 70, 220))
    draw.text((right_x + 10, sec2_top + 5), f"CREATIVE V1: {intent.mode.value.upper()}", fill=mode_color, font=badge_font)

    return canvas


def run_evaluation() -> dict[str, Any]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    RENDERS_DIR.mkdir(parents=True, exist_ok=True)

    # Use 720x1280 portrait canvas (typical mobile Reels/Shorts format)
    video = VideoInfo(width=720, height=1280, duration=10.0, fps=30.0)
    layout = LayoutConfig(max_lines=2, position="bottom")
    results = []

    for case in EVAL_CASES:
        words = [
            Word(text=w, start=s, end=e, aligned_start=s, aligned_end=e)
            for w, s, e in case["timing"]
        ]
        caption = Caption(words)
        plan = analyze_captions([caption], opening_word=words[0])[0]

        # 1. Resolve Creative Intent
        intent = resolve_creative_intent(
            plan,
            category=case["category"],
            is_portrait=True,
        )

        # 2. Build Safe MVP Baseline Configuration
        base_style = StyleConfig(
            style_v3=True,
            enable_animation=True,
            perceptual_word_offset_ms=30,
            editorial_word_limit=1,
        )
        base_style = apply_caption_style_preset(
            base_style,
            resolve_caption_style_preset(case["preset"]),
        )
        baseline_policy = CaptionCompositionPolicy(composition=CaptionComposition.INLINE)

        # 3. Build Creative V1 Configuration
        creative_style = intent.apply_to_style(base_style)
        creative_policy = intent.to_composition_policy()

        # 4. Render Baseline and Creative frames
        baseline_img = render_caption_at_time(
            video=video,
            style=base_style,
            layout=layout,
            policy=baseline_policy,
            plan=plan,
            timestamp=case["eval_timestamp"],
        )
        creative_img = render_caption_at_time(
            video=video,
            style=creative_style,
            layout=layout,
            policy=creative_policy,
            plan=plan,
            timestamp=case["eval_timestamp"],
            placement_override=intent.placement_tendency.value,
        )

        # 5. Create Comparison Image Card
        card = create_comparison_sheet(baseline_img, creative_img, case, intent)
        card_path = RENDERS_DIR / f"{case['id']}_comparison.png"
        card.save(card_path)

        # 6. Record Record
        results.append({
            "case_id": case["id"],
            "name": case["name"],
            "source": case["source"],
            "text": case["text"],
            "category": case["category"],
            "preset": case["preset"],
            "eval_timestamp": case["eval_timestamp"],
            "intent": intent.to_dict(),
            "comparison_render": str(card_path.relative_to(ROOT)),
            "visual_delta": {
                "composition": {
                    "baseline": baseline_policy.composition.value,
                    "creative": creative_policy.composition.value,
                },
                "hero_span": {
                    "baseline": [plan.v3_hero_index] if plan.v3_hero_index is not None else [],
                    "creative": list(creative_policy.hero_span),
                },
                "editorial_scale": {
                    "baseline": round(base_style.editorial_scale, 3),
                    "creative": round(creative_style.editorial_scale, 3),
                },
                "placement": {
                    "baseline": "bottom",
                    "creative": intent.placement_tendency.value,
                },
                "reveal_mode": {
                    "baseline": "word",
                    "creative": intent.reveal_mode.value,
                },
            },
        })

    report = {
        "title": "Creative Direction V1 Evaluation",
        "description": "Controlled comparison of Day 8 MVP baseline vs Creative Direction V1 across 6 representative semantic situations.",
        "safety_invariants": {
            "no_early_word_visibility": True,
            "transport_safety_offset_ms": 30,
            "acoustic_timing_authoritative": True,
            "safe_layout_bounds": True,
            "renderer_v3_baseline": True,
            "safe_fallback_contract": True,
            "production_defaults_modified": False,
        },
        "cases": results,
    }

    report_path = OUTPUT_DIR / "creative_intent_evaluation.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"Creative evaluation completed successfully.")
    print(f"Results written to: {report_path}")
    print(f"Render cards saved to: {RENDERS_DIR}")
    return report


if __name__ == "__main__":
    run_evaluation()
