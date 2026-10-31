"""Generate deterministic evaluation previews for every bundled FontProfile."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from magic_hour_subtitles._3_creative.planning.caption_analysis import analyze_captions
from magic_hour_subtitles._3_creative.typography.font_profiles import FontCategory, resolve_font_profile
from magic_hour_subtitles._4_layout.layout import LayoutEngine, resolve_visual_config
from magic_hour_subtitles.core.models import Caption, LayoutConfig, StyleConfig, VideoInfo, Word
from magic_hour_subtitles._5_render.renderer import SubtitleRenderer
from magic_hour_subtitles._3_creative.style.content_style_policies import PlacementPolicyType, StyleFamily, StyleProfile
from magic_hour_subtitles._3_creative.style.renderer_style_defaults import apply_style_profile
from magic_hour_subtitles.core.contracts import CaptionStyleMode


SAMPLES = (
    ("Meet the new Zephyrus Duo", 3),
    ("RTX 5090 GPU performance", 3),
    ("This display looks incredible", 3),
    ("240Hz OLED gaming", 1),
)


def render_profile(category: FontCategory, output_path: Path) -> Path:
    video = VideoInfo(720, 1280, 30, 5)
    profile = resolve_font_profile(category)
    policy = StyleProfile(
        StyleFamily.CLEAN_EDITORIAL,
        PlacementPolicyType.BOTTOM_CENTER_SAFE,
        category,
    )
    style, layout = resolve_visual_config(
        video,
        StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC, opening_fade_duration_ms=0),
        LayoutConfig(position="bottom-center-safe", margin_x=72, margin_y=64),
    )
    style = apply_style_profile(style, policy)
    engine = LayoutEngine(video, style, layout)

    samples = []
    for text, hero_index in SAMPLES:
        words = [Word(token, index * .25, (index + 1) * .25)
                 for index, token in enumerate(text.split())]
        body_plan = replace(
            analyze_captions([Caption(words)])[0], dynamic_hero_index=None,
        )
        hero_word = words[hero_index]
        hero_plan = replace(
            analyze_captions([Caption([hero_word])])[0], dynamic_hero_index=0,
        )
        pair = []
        for plan in (body_plan, hero_plan):
            state = engine.build_dynamic_states([plan])[-1]
            pair.append(replace(
                state,
                rendered_words=[replace(word, opacity=1.0) for word in state.rendered_words],
            ))
        samples.append(pair)

    canvas = Image.new("RGBA", (video.width, video.height), "#10131A")
    draw = ImageDraw.Draw(canvas)
    title_font = ImageFont.truetype(style.font_path, 28)
    detail_font = ImageFont.truetype(style.font_path, 19)
    draw.text((48, 55), category.value.replace("-", " ").upper(),
              font=title_font, fill="#FFFFFF")
    draw.text((48, 105),
              f"{profile.body_font}  +  {profile.hero_font}",
              font=detail_font, fill="#9DA8BC")
    draw.text((48, 142),
              f"body {profile.body_scale:.2f}x  /  hero {profile.hero_scale:.2f}x",
              font=detail_font, fill="#758198")
    renderer = SubtitleRenderer(video, style)
    for row, pair in enumerate(samples):
        row_center = 300 + row * 235
        for state, target_y in zip(pair, (row_center - 38, row_center + 55)):
            overlay = renderer.render(state)
            bounds = overlay.getbbox()
            if bounds is None:
                continue
            caption = overlay.crop(bounds)
            canvas.alpha_composite(
                caption,
                ((video.width - caption.width) // 2, target_y - caption.height // 2),
            )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(output_path, quality=94)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/font_profile_preview"),
    )
    args = parser.parse_args()
    for category in FontCategory:
        path = render_profile(category, args.output_dir / f"{category.value}.png")
        print(path)


if __name__ == "__main__":
    main()
