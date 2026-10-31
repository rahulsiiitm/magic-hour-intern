"""Render an evaluation-only contact sheet through category typography routing."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from magic_hour_subtitles._3_creative.planning.caption_analysis import analyze_captions
from magic_hour_subtitles._3_creative.typography.font_profiles import font_profile_metadata
from magic_hour_subtitles._4_layout.layout import LayoutEngine, resolve_visual_config
from magic_hour_subtitles.core.models import Caption, LayoutConfig, StyleConfig, VideoInfo, Word
from magic_hour_subtitles._5_render.renderer import SubtitleRenderer
from magic_hour_subtitles._3_creative.style.content_style_policies import ContentCategory, resolve_style_profile
from magic_hour_subtitles._3_creative.style.renderer_style_defaults import apply_style_profile
from magic_hour_subtitles._3_creative.typography.typography import FONT_REGISTRY
from scripts.benchmark.utils import write_json
from magic_hour_subtitles.core.contracts import CaptionStyleMode


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = ROOT / ".tmp" / "category_typography_evaluation"
SAMPLE_TEXT = "Make every moment count"
HERO_INDEX = 2
PREVIEW_SIZE = (720, 480)


def resolve_category_preview(
    category: ContentCategory,
) -> tuple[SubtitleRenderer, object, dict]:
    """Resolve one category through the production profile and renderer path."""
    video = VideoInfo(*PREVIEW_SIZE, 30.0, 2.0)
    profile = resolve_style_profile(category)
    style, layout = resolve_visual_config(
        video,
        StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC),
        LayoutConfig(
            position="bottom-center-safe",
            margin_x=72,
            margin_y=72,
        ),
    )
    style = apply_style_profile(style, profile)
    words = [
        Word(token, index * 0.35, (index + 1) * 0.35)
        for index, token in enumerate(SAMPLE_TEXT.split())
    ]
    plan = replace(
        analyze_captions([Caption(words)])[0],
        dynamic_hero_index=HERO_INDEX,
    )
    state = LayoutEngine(video, style, layout).build_dynamic_states([plan])[-1]
    state = replace(
        state,
        rendered_words=[replace(word, opacity=1.0) for word in state.rendered_words],
    )
    renderer = SubtitleRenderer(video, style)
    selection = {
        "content_category": category.value,
        "style_family": profile.style_family.value,
        **font_profile_metadata(profile.font_category),
        "font_size": renderer.style.font_size,
        "hero_scale": renderer.style.editorial_scale,
        "renderer_normal_font_file": renderer.style.font_path,
        "renderer_hero_font_file": renderer.style.editorial_font_path,
    }
    if Path(selection["normal_font_file"]).resolve() != Path(renderer.style.font_path).resolve():
        raise RuntimeError("renderer normal font does not match category profile")
    if Path(selection["hero_font_file"]).resolve() != Path(renderer.style.editorial_font_path).resolve():
        raise RuntimeError("renderer hero font does not match category profile")
    return renderer, state, selection


def render_category_preview(category: ContentCategory, output_path: Path) -> dict:
    renderer, state, selection = resolve_category_preview(category)
    width, height = PREVIEW_SIZE
    canvas = Image.new("RGBA", PREVIEW_SIZE, "#171B24")
    draw = ImageDraw.Draw(canvas)
    label_font = ImageFont.truetype(str(FONT_REGISTRY["inter_medium"].path), 22)
    detail_font = ImageFont.truetype(str(FONT_REGISTRY["inter_medium"].path), 15)
    draw.rectangle((0, 0, width, 158), fill="#202633")
    draw.rectangle((0, 158, width, 162), fill="#394254")
    draw.text(
        (36, 28), category.value.replace("-", " ").upper(),
        font=label_font, fill="#FFFFFF",
    )
    draw.text(
        (36, 68),
        f"{selection['style_family']}  /  {selection['font_profile']}",
        font=detail_font, fill="#AFC1DC",
    )
    draw.text(
        (36, 98),
        f"BODY  {selection['normal_font_key']} ({selection['normal_weight']})",
        font=detail_font, fill="#C7D0DF",
    )
    draw.text(
        (36, 124),
        f"HERO  {selection['hero_font_key']} ({selection['hero_weight']})  "
        f"{selection['hero_scale']:.2f}x",
        font=detail_font, fill="#C7D0DF",
    )
    canvas.alpha_composite(renderer.render(state))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(output_path, quality=95)
    selection["output_image"] = str(output_path.resolve())
    return selection


def create_contact_sheet(images: list[Path], output_path: Path) -> Path:
    columns = 3
    rows = (len(images) + columns - 1) // columns
    sheet = Image.new("RGB", (PREVIEW_SIZE[0] * columns, PREVIEW_SIZE[1] * rows), "#0B0D12")
    for index, path in enumerate(images):
        with Image.open(path) as preview:
            sheet.paste(preview.convert("RGB"), (
                index % columns * PREVIEW_SIZE[0],
                index // columns * PREVIEW_SIZE[1],
            ))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path, quality=95)
    return output_path


def evaluate(output_dir: Path) -> Path:
    output_dir = output_dir.resolve()
    records = []
    images = []
    for category in ContentCategory:
        image_path = output_dir / f"{category.value}.png"
        records.append(render_category_preview(category, image_path))
        images.append(image_path)
    contact_sheet = create_contact_sheet(images, output_dir / "category-typography-contact-sheet.jpg")
    write_json(output_dir / "typography-routing.json", {
        "schema_version": 1,
        "evaluation_only": True,
        "sample_text": SAMPLE_TEXT,
        "hero_word": SAMPLE_TEXT.split()[HERO_INDEX],
        "placement": "bottom-center-safe",
        "contact_sheet": str(contact_sheet),
        "categories": records,
    })
    return contact_sheet


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)
    print(evaluate(args.output_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
