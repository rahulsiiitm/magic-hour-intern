"""Evaluation-only rendering of identical captions through every creative preset."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from magic_hour_subtitles._3_creative.planning.caption_analysis import analyze_captions
from magic_hour_subtitles._3_creative.style.caption_style_presets import (
    CAPTION_STYLE_PRESETS,
    FONT_FAMILY_BY_KEY,
    FONT_TYPOGRAPHY_CLASS_BY_KEY,
    CaptionStylePresetName,
    apply_caption_style_preset,
    caption_style_preset_metadata,
)
from magic_hour_subtitles._5_render.compositor import compose
from magic_hour_subtitles._0_media.ffmpeg import get_video_info, run_ffmpeg
from magic_hour_subtitles._4_layout.layout import LayoutEngine, resolve_visual_config
from magic_hour_subtitles.core.models import Caption, LayoutConfig, StyleConfig, Word
from magic_hour_subtitles._5_render.renderer import SubtitleRenderer
from magic_hour_subtitles._3_creative.typography.typography import FONT_REGISTRY
from scripts.benchmark.utils import write_json
from scripts.benchmark.evaluate_caption_visuals import VisualSample, discover_manifest
from magic_hour_subtitles.core.contracts import CaptionStyleMode


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = ROOT / "benchmarks" / "manifests" / "visual" / "classification.json"
DEFAULT_OUTPUT_ROOT = ROOT / ".tmp" / "caption_style_preset_evaluation"
DEFAULT_VIDEO_IDS = ("asus-product-tech", "minecraft-collapse-gameplay")
SAMPLE_TEXT = "Make every moment count"
HERO_INDEX = 2
CLIP_SECONDS = 6.0
CONTACT_FRAME_SECONDS = 2.3
HERO_FONT_LAB = (
    ("Allura", "allura_regular", 1.48, 0.0, -0.030),
    ("Caveat", "caveat_bold", 1.40, 0.0, -0.015),
    ("Playfair", "playfair_display_bold", 1.28, 0.005, 0.0),
    ("Cormorant", "cormorant_garamond_bold", 1.30, 0.005, 0.0),
    ("Instrument Italic", "instrument_serif_italic", 1.26, 0.0, -0.015),
    ("Anton", "anton_regular", 1.40, 0.010, -0.010),
    ("Barlow Condensed", "barlow_condensed_bold", 1.34, 0.020, -0.010),
    ("Rajdhani", "rajdhani_bold", 1.30, 0.020, -0.010),
)
PAIRING_MATRIX = (
    ("CLEAN + SCRIPT", "montserrat_bold", "allura_regular", 1.48, -0.030),
    ("CLEAN + HANDWRITTEN", "manrope_medium", "caveat_bold", 1.40, -0.015),
    ("CLEAN + EDITORIAL", "inter_medium", "playfair_display_bold", 1.28, 0.0),
    ("CLEAN + ITALIC", "manrope_medium", "instrument_serif_italic", 1.26, -0.015),
    ("GEOMETRIC + DISPLAY", "space_grotesk_medium", "rajdhani_bold", 1.30, -0.010),
    ("GEOMETRIC + HEAVY", "poppins_semibold", "anton_regular", 1.40, -0.010),
    ("CONDENSED + HEAVY", "barlow_condensed_semibold", "anton_regular", 1.48, -0.015),
    ("SANS + SERIF", "manrope_medium", "cormorant_garamond_bold", 1.30, 0.0),
    ("SANS + DISPLAY", "inter_medium", "anton_regular", 1.36, -0.010),
    ("GEOMETRIC + SCRIPT", "space_grotesk_medium", "allura_regular", 1.46, -0.030),
    ("MONTSERRAT + CAVEAT", "montserrat_bold", "caveat_bold", 1.40, -0.015),
    ("POPPINS + PLAYFAIR", "poppins_semibold", "playfair_display_bold", 1.28, 0.0),
)
HERO_SCALE_EXPERIMENTS = (
    ("SCRIPT", "allura_regular", -0.030),
    ("SERIF", "playfair_display_bold", 0.0),
    ("HEAVY", "anton_regular", -0.010),
)


def stage_short_clip(sample: VisualSample, output_path: Path) -> Path:
    """Create one short, deterministic evaluation clip from a benchmark video."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    run_ffmpeg(
        "-y",
        "-ss", "0",
        "-i", str(sample.input_path),
        "-t", str(CLIP_SECONDS),
        "-map", "0:v:0",
        "-map", "0:a?",
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "18",
        "-c:a", "aac",
        "-b:a", "160k",
        str(output_path),
    )
    return output_path


def shared_caption_plan():
    """Build fixed words and timings shared by every video and preset."""
    words = [
        Word(token, 0.40 + index * 0.55, 0.95 + index * 0.55)
        for index, token in enumerate(SAMPLE_TEXT.split())
    ]
    return replace(
        analyze_captions([Caption(words)])[0],
        dynamic_hero_index=HERO_INDEX,
    )


def render_sample(sample: VisualSample, output_root: Path) -> list[dict]:
    sample_root = output_root / sample.id
    source_clip = stage_short_clip(sample, sample_root / "source-clip.mp4")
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
    plan = shared_caption_plan()
    records = []
    for preset in CAPTION_STYLE_PRESETS.values():
        style = apply_caption_style_preset(base_style, preset)
        states = LayoutEngine(video, style, layout).build_dynamic_states([plan])
        output_video = sample_root / f"{preset.name.value}.mp4"
        compose(
            source_video=source_clip,
            output_path=output_video,
            states=states,
            video_info=video,
            style=style,
        )
        metadata = caption_style_preset_metadata(preset, style)
        records.append({
            "video_id": sample.id,
            "input_video": str(sample.input_path),
            "source_clip": str(source_clip),
            "output_video": str(output_video),
            "placement": layout.position,
            "sample_text": SAMPLE_TEXT,
            "word_timings": [
                {"word": word.text, "start": word.start, "end": word.end}
                for word in plan.caption.words
            ],
            **metadata,
        })
    return records


def extract_contact_frame(video_path: Path, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    run_ffmpeg(
        "-y",
        "-ss", str(CONTACT_FRAME_SECONDS),
        "-i", str(video_path),
        "-frames:v", "1",
        str(output_path),
    )
    return output_path


def create_contact_sheet(sample_root: Path, records: list[dict]) -> Path:
    tile_width, tile_height = 380, 600
    columns = 4
    rows = 2
    sheet = Image.new("RGB", (tile_width * columns, tile_height * rows), "#090B10")
    label_font = ImageFont.truetype(str(FONT_REGISTRY["inter_bold"].path), 19)
    detail_font = ImageFont.truetype(str(FONT_REGISTRY["inter_medium"].path), 13)
    for index, record in enumerate(records):
        frame_path = extract_contact_frame(
            Path(record["output_video"]),
            sample_root / "frames" / f"{record['caption_style_preset']}.png",
        )
        with Image.open(frame_path) as source:
            frame = source.convert("RGB")
            frame.thumbnail((tile_width, tile_height - 72), Image.Resampling.LANCZOS)
        tile = Image.new("RGB", (tile_width, tile_height), "#11151E")
        tile.paste(frame, ((tile_width - frame.width) // 2, 72))
        draw = ImageDraw.Draw(tile)
        draw.text(
            (16, 12), record["caption_style_preset"].replace("-", " ").upper(),
            font=label_font, fill="#FFFFFF",
        )
        draw.text(
            (16, 42),
            f"{record['normal_font_key']} + {record['hero_font_key']}",
            font=detail_font, fill="#AFC1DC",
        )
        sheet.paste(tile, (
            index % columns * tile_width,
            index // columns * tile_height,
        ))
    output_path = sample_root / "preset-contact-sheet.jpg"
    sheet.save(output_path, quality=95)
    return output_path


def render_style_still(
    source_frame: Path,
    video,
    style: StyleConfig,
    layout: LayoutConfig,
    plan,
    output_path: Path,
) -> Path:
    """Render the same settled animation state over one immutable video frame."""
    states = LayoutEngine(video, style, layout).build_dynamic_states([plan])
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
    return output_path


def create_study_sheet(
    records: list[dict],
    output_path: Path,
    *,
    columns: int = 4,
) -> Path:
    tile_width, tile_height = 380, 600
    rows = (len(records) + columns - 1) // columns
    sheet = Image.new("RGB", (tile_width * columns, tile_height * rows), "#090B10")
    label_font = ImageFont.truetype(str(FONT_REGISTRY["inter_bold"].path), 18)
    detail_font = ImageFont.truetype(str(FONT_REGISTRY["inter_medium"].path), 13)
    for index, record in enumerate(records):
        with Image.open(record["output_image"]) as source:
            frame = source.convert("RGB")
            frame.thumbnail((tile_width, tile_height - 76), Image.Resampling.LANCZOS)
        tile = Image.new("RGB", (tile_width, tile_height), "#11151E")
        tile.paste(frame, ((tile_width - frame.width) // 2, 76))
        draw = ImageDraw.Draw(tile)
        draw.text((14, 10), record["label"], font=label_font, fill="#FFFFFF")
        draw.text((14, 39), record["detail"], font=detail_font, fill="#AFC1DC")
        sheet.paste(tile, (
            index % columns * tile_width,
            index // columns * tile_height,
        ))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path, quality=95)
    return output_path


def render_typography_studies(
    source_clip: Path,
    video,
    base_style: StyleConfig,
    layout: LayoutConfig,
    plan,
    sample_root: Path,
) -> dict:
    """Build controlled hero-font, pairing, and scale studies on one frame."""
    creator = CAPTION_STYLE_PRESETS[CaptionStylePresetName.CREATOR_STORY]
    study_root = sample_root / "typography-studies"
    source_frame = extract_contact_frame(source_clip, study_root / "source-frame.png")

    hero_records = []
    for label, hero_font, hero_scale, hero_tracking, baseline in HERO_FONT_LAB:
        candidate = replace(
            creator,
            primary_font="montserrat_bold",
            hero_font=hero_font,
            hero_scale=hero_scale,
            highlight_tracking_em=hero_tracking,
            hero_baseline_adjustment_em=baseline,
        )
        style = apply_caption_style_preset(base_style, candidate)
        output_image = render_style_still(
            source_frame, video, style, layout, plan,
            study_root / "hero-font-lab" / f"{hero_font}.jpg",
        )
        metadata = caption_style_preset_metadata(candidate, style)
        hero_records.append({
            "label": f"MONTSERRAT + {label.upper()}",
            "detail": f"{metadata['hero_scale']:.2f}x / {metadata['hero_typography_class']}",
            "output_image": str(output_image),
            **caption_style_preset_metadata(candidate, style),
        })
    hero_sheet = create_study_sheet(
        hero_records,
        study_root / "montserrat-hero-font-lab.jpg",
    )

    matrix_records = []
    for index, (axis, primary_font, hero_font, scale, baseline) in enumerate(PAIRING_MATRIX):
        candidate = replace(
            creator,
            primary_font=primary_font,
            hero_font=hero_font,
            hero_scale=scale,
            hero_baseline_adjustment_em=baseline,
        )
        style = apply_caption_style_preset(base_style, candidate)
        output_image = render_style_still(
            source_frame, video, style, layout, plan,
            study_root / "pairing-matrix" / f"{index + 1:02d}.jpg",
        )
        metadata = caption_style_preset_metadata(candidate, style)
        matrix_records.append({
            "label": axis,
            "detail": f"{metadata['normal_font_family']} + {metadata['hero_font_family']} / {scale:.2f}x",
            "output_image": str(output_image),
            **metadata,
        })
    matrix_sheet = create_study_sheet(
        matrix_records,
        study_root / "font-pairing-matrix.jpg",
    )

    scale_records = []
    for row, (accent_class, hero_font, baseline) in enumerate(HERO_SCALE_EXPERIMENTS):
        for column, scale in enumerate((1.20, 1.30, 1.40, 1.50)):
            candidate = replace(
                creator,
                primary_font="montserrat_bold",
                hero_font=hero_font,
                hero_scale=scale,
                hero_baseline_adjustment_em=baseline,
            )
            style = apply_caption_style_preset(base_style, candidate)
            output_image = render_style_still(
                source_frame, video, style, layout, plan,
                study_root / "hero-scale" / f"{row + 1}-{column + 1}.jpg",
            )
            metadata = caption_style_preset_metadata(candidate, style)
            scale_records.append({
                "label": f"{accent_class} {scale:.2f}x",
                "detail": f"{metadata['hero_font_family']} / {metadata['hero_effective_size']}px",
                "output_image": str(output_image),
                **metadata,
            })
    scale_sheet = create_study_sheet(
        scale_records,
        study_root / "hero-scale-study.jpg",
    )

    return {
        "source_frame": str(source_frame),
        "hero_font_lab_sheet": str(hero_sheet),
        "hero_font_lab": hero_records,
        "pairing_matrix_sheet": str(matrix_sheet),
        "pairing_matrix": matrix_records,
        "hero_scale_sheet": str(scale_sheet),
        "hero_scale_experiments": scale_records,
    }


def evaluate(
    manifest: Path,
    output_root: Path,
    video_ids: set[str],
) -> Path:
    output_root = output_root.resolve()
    samples = discover_manifest(manifest, selected_ids=video_ids)
    all_records = []
    contact_sheets = []
    typography_studies = None
    for sample in samples:
        records = render_sample(sample, output_root)
        all_records.extend(records)
        contact_sheets.append(str(create_contact_sheet(output_root / sample.id, records)))
        if typography_studies is None:
            sample_root = output_root / sample.id
            source_clip = sample_root / "source-clip.mp4"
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
            typography_studies = render_typography_studies(
                source_clip,
                video,
                base_style,
                layout,
                shared_caption_plan(),
                sample_root,
            )
    summary_path = output_root / "preset-summary.json"
    write_json(summary_path, {
        "schema_version": 2,
        "evaluation_only": True,
        "classification_used": False,
        "fusion_used": False,
        "content_category": None,
        "placement": "bottom-center-safe",
        "clip_seconds": CLIP_SECONDS,
        "sample_text": SAMPLE_TEXT,
        "hero_word": SAMPLE_TEXT.split()[HERO_INDEX],
        "video_ids": [sample.id for sample in samples],
        "preset_count": len(CAPTION_STYLE_PRESETS),
        "render_count": len(all_records),
        "contact_sheets": contact_sheets,
        "typography_studies": typography_studies,
        "font_inventory": [
            {
                "key": key,
                "family": FONT_FAMILY_BY_KEY[key],
                "typography_class": FONT_TYPOGRAPHY_CLASS_BY_KEY[key],
                "display_name": font.display_name,
                "file": str(font.path),
                "available": font.path.is_file(),
            }
            for key, font in FONT_REGISTRY.items()
        ],
        "renders": all_records,
    })
    return summary_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--video-id", action="append", dest="video_ids")
    args = parser.parse_args(argv)
    summary = evaluate(
        args.manifest,
        args.output_root,
        set(args.video_ids or DEFAULT_VIDEO_IDS),
    )
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
