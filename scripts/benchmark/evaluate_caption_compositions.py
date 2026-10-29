"""Evaluation-only boards for V3 caption composition policies and hero spans."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

from PIL import Image

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from magic_hour_subtitles._3_creative.planning.caption_analysis import analyze_captions
from magic_hour_subtitles._4_layout.caption_composition import (
    PRESET_COMPOSITION_PREFERENCES,
    CaptionComposition,
    CaptionCompositionPolicy,
    apply_composition_effects,
)
from magic_hour_subtitles._3_creative.style.caption_style_presets import (
    apply_caption_style_preset,
    caption_style_preset_metadata,
    resolve_caption_style_preset,
)
from magic_hour_subtitles._0_media.ffmpeg import get_video_info
from magic_hour_subtitles._4_layout.layout import LayoutEngine, resolve_visual_config
from magic_hour_subtitles.core.models import Caption, LayoutConfig, StyleConfig, Word
from magic_hour_subtitles._5_render.renderer import SubtitleRenderer
from scripts.benchmark.utils import write_json
from scripts.benchmark.evaluate_caption_style_presets import (
    CONTACT_FRAME_SECONDS,
    DEFAULT_MANIFEST,
    SAMPLE_TEXT,
    create_study_sheet,
    extract_contact_frame,
    shared_caption_plan,
    stage_short_clip,
)
from scripts.benchmark.evaluate_caption_visuals import discover_manifest
from magic_hour_subtitles.core.contracts import CaptionStyleMode


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_ROOT = ROOT / ".tmp" / "caption_composition_evaluation"
VIDEO_ID = "asus-product-tech"
PHRASE_TEXT = "This changed everything"
MAIN_PRESETS = (
    "creator-story",
    "social-punch",
    "sports-hype",
    "cinematic-minimal",
    "tech-premium",
)
PHRASE_PRESETS = (
    "creator-story",
    "social-punch",
    "cinematic-minimal",
)


def phrase_caption_plan():
    words = [
        Word(token, 0.40 + index * 0.65, 0.95 + index * 0.65)
        for index, token in enumerate(PHRASE_TEXT.split())
    ]
    return replace(
        analyze_captions([Caption(words)])[0],
        dynamic_hero_index=1,
    )


def composition_policy(
    preset_name: str,
    composition: CaptionComposition,
    hero_span: tuple[int, ...],
) -> CaptionCompositionPolicy:
    energetic = preset_name in {"social-punch", "sports-hype"}
    tech_plate = (
        preset_name == "tech-premium"
        and composition is CaptionComposition.TWO_LINE_BALANCED
    )
    return CaptionCompositionPolicy(
        composition=composition,
        hero_span=hero_span,
        hero_uppercase=energetic,
        line_gap_multiplier=(
            1.70 if composition is CaptionComposition.HERO_CENTERED
            else 1.25 if composition is CaptionComposition.HERO_SECOND_LINE
            else 1.0
        ),
        stroke_width=1 if energetic else 0,
        stroke_color="#111111",
        stroke_alpha=200 if energetic else 255,
        backplate_enabled=tech_plate,
        backplate_color="#07151D",
        backplate_alpha=82 if tech_plate else 0,
        backplate_padding_ratio=0.13,
        backplate_radius_ratio=0.10,
    )


def render_composition(
    source_frame: Path,
    video,
    base_style: StyleConfig,
    layout: LayoutConfig,
    plan,
    preset_name: str,
    policy: CaptionCompositionPolicy,
    output_path: Path,
) -> dict:
    preset = resolve_caption_style_preset(preset_name)
    style = apply_composition_effects(
        apply_caption_style_preset(base_style, preset),
        policy,
    )
    engine = LayoutEngine(video, style, layout, policy)
    states = engine.build_dynamic_states([plan])
    state = next(
        (item for item in states if item.start <= CONTACT_FRAME_SECONDS < item.end),
        states[-1],
    )
    overlay = SubtitleRenderer(video, style).render(state)
    with Image.open(source_frame) as source:
        composited = source.convert("RGBA")
    composited.alpha_composite(overlay)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    composited.convert("RGB").save(output_path, quality=95)

    diagnostics = engine.get_composition_diagnostics(plan)
    if diagnostics is None:
        raise RuntimeError("composition diagnostics were not generated")
    final_bbox = overlay.getbbox()
    return {
        "label": f"{preset_name.replace('-', ' ').upper()} / {policy.composition.value.upper()}",
        "detail": " | ".join(diagnostics.resolved_lines),
        "output_image": str(output_path),
        "preset": preset_name,
        "composition_policy": policy.composition.value,
        "word_timings": [
            {"text": word.text, "start": word.start, "end": word.end}
            for word in plan.caption.words
        ],
        **caption_style_preset_metadata(preset, style),
        **diagnostics.to_dict(),
        "final_bounding_box": list(final_bbox) if final_bbox else None,
        "stroke": {
            "width": style.outline_width,
            "color": style.outline_color,
            "alpha": style.outline_alpha,
        },
        "backplate": {
            "enabled": style.backplate_enabled,
            "color": style.backplate_color,
            "alpha": style.backplate_alpha,
        },
    }


def evaluate(manifest: Path, output_root: Path) -> Path:
    output_root = output_root.resolve()
    sample = discover_manifest(manifest, selected_ids={VIDEO_ID})[0]
    source_clip = stage_short_clip(sample, output_root / "source-clip.mp4")
    video = get_video_info(source_clip)
    base_style, layout = resolve_visual_config(
        video,
        StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC),
        LayoutConfig(
            position="bottom-center-safe",
            margin_x=round(video.width * 0.10),
            margin_y=round(video.height * 0.05),
            max_lines=2,
        ),
    )
    source_frame = extract_contact_frame(source_clip, output_root / "source-frame.png")

    main_records = []
    for preset_name in MAIN_PRESETS:
        for composition in PRESET_COMPOSITION_PREFERENCES[preset_name]:
            if composition not in {
                CaptionComposition.INLINE,
                CaptionComposition.HERO_SECOND_LINE,
                CaptionComposition.HERO_CENTERED,
                CaptionComposition.TWO_LINE_BALANCED,
            }:
                continue
            policy = composition_policy(preset_name, composition, (2,))
            main_records.append(render_composition(
                source_frame,
                video,
                base_style,
                layout,
                shared_caption_plan(),
                preset_name,
                policy,
                output_root / "main" / f"{preset_name}-{composition.value}.jpg",
            ))
    main_sheet = create_study_sheet(
        main_records,
        output_root / "caption-composition-board.jpg",
        columns=4,
    )

    phrase_records = []
    for preset_name in PHRASE_PRESETS:
        for composition in (
            CaptionComposition.INLINE,
            CaptionComposition.HERO_SECOND_LINE,
            CaptionComposition.HERO_CENTERED,
        ):
            policy = composition_policy(preset_name, composition, (1, 2))
            phrase_records.append(render_composition(
                source_frame,
                video,
                base_style,
                layout,
                phrase_caption_plan(),
                preset_name,
                policy,
                output_root / "phrase" / f"{preset_name}-{composition.value}.jpg",
            ))
    phrase_sheet = create_study_sheet(
        phrase_records,
        output_root / "hero-phrase-composition-board.jpg",
        columns=3,
    )

    summary_path = output_root / "composition-summary.json"
    write_json(summary_path, {
        "schema_version": 1,
        "evaluation_only": True,
        "classification_used": False,
        "fusion_used": False,
        "source_video": str(sample.input_path),
        "source_frame": str(source_frame),
        "placement": layout.position,
        "main_caption": SAMPLE_TEXT,
        "main_hero_span": ["moment"],
        "main_board": str(main_sheet),
        "main_renders": main_records,
        "phrase_caption": PHRASE_TEXT,
        "phrase_hero_span": ["changed", "everything"],
        "phrase_board": str(phrase_sheet),
        "phrase_renders": phrase_records,
        "preset_preferences": {
            name: [policy.value for policy in policies]
            for name, policies in PRESET_COMPOSITION_PREFERENCES.items()
        },
    })
    return summary_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    args = parser.parse_args(argv)
    print(evaluate(args.manifest, args.output_root))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
