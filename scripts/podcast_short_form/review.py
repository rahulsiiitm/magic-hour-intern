"""Reference contact sheets and normal-renderer probes; never burn over source text.

Usage: python -m scripts.podcast_short_form.review --sahar PATH --tom PATH
Probe wording/timing is illustrative, not a transcription or a recreation.
"""
import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import cv2
from PIL import Image, ImageDraw

from magic_hour_subtitles.caption_analysis import analyze_captions
from magic_hour_subtitles.caption_style_presets import apply_caption_style_preset
from magic_hour_subtitles.compositor import compose
from magic_hour_subtitles.ffmpeg import run_ffmpeg
from magic_hour_subtitles.layout import resolve_visual_config
from magic_hour_subtitles.models import Caption, LayoutConfig, StyleConfig, VideoInfo, Word
from magic_hour_subtitles.podcast_short_form import select_short_form_preset, build_editorial_states
from magic_hour_subtitles.style_profiles import ContentCategory, resolve_podcast_format


def review(source, slug, category, root):
    output = root / slug
    output.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise ValueError(f"Cannot decode reference: {source}")
    fps = capture.get(cv2.CAP_PROP_FPS)
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    video = VideoInfo(int(capture.get(3)), int(capture.get(4)), fps, count / fps)
    sheet = Image.new("RGB", (1600, 960))
    times = [video.duration * (i + .5) / 12 for i in range(12)]
    for i, timestamp in enumerate(times):
        capture.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
        ok, frame = capture.read()
        if not ok:
            raise ValueError(f"Cannot decode {source} at {timestamp:.3f}s")
        picture = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        picture.thumbnail((400, 290))
        x, y = i % 4 * 400, i // 4 * 320
        sheet.paste(picture, (x, y))
        ImageDraw.Draw(sheet).text((x + 8, y + 295), f"{timestamp:.3f}s", fill="white")
    capture.release()
    sheet.save(output / "reference.jpg")

    # Retain reference dimensions but render on a neutral plate: the supplied
    # references already have baked-in subtitles that cannot be removed cleanly.
    podcast_format, _ = resolve_podcast_format(category, video.duration)
    preset = select_short_form_preset(category, podcast_format, is_v3=True)
    style, layout = resolve_visual_config(video, StyleConfig(style_v3=True), LayoutConfig(position="center", max_lines=2))
    style = apply_caption_style_preset(style, preset)
    captions = []
    for start, text in [(0.3, "Anything is possible"), (2.2, "You can recover"), (4.2, "Work and rest")]:
        captions.append(Caption([Word(word, start + i * .4, start + (i + 1) * .4)
                                 for i, word in enumerate(text.split())]))
    plans = [replace(p, v3_hero_index=2) for p in analyze_captions(captions)]
    states, placements, treatments = build_editorial_states(plans, video, style, layout)
    probe_video = replace(video, duration=6)
    plate = output / "neutral-plate.mp4"
    run_ffmpeg("-y", "-f", "lavfi", "-i",
               f"color=c=0x15191f:s={video.width}x{video.height}:r={fps}:d=6",
               "-c:v", "libx264", "-pix_fmt", "yuv420p", str(plate))
    result = output / "renderer-probe.mp4"
    compose(plate, result, states, probe_video, style)
    run_ffmpeg("-v", "error", "-i", str(result), "-f", "null", "-")
    (output / "review.json").write_text(json.dumps({
        "reference": str(source), "video": asdict(video), "sample_times": times,
        "preset": preset.name.value, "probe_is_transcription": False,
        "treatments": treatments,
        "rendered_video_fully_decoded": True,
    }, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sahar", type=Path, required=True)
    parser.add_argument("--tom", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/podcast_short_form_reference"))
    args = parser.parse_args()
    review(args.sahar, "sahar", ContentCategory.TALKING_HEAD, args.output)
    review(args.tom, "tom", ContentCategory.PODCAST_INTERVIEW, args.output)


if __name__ == "__main__":
    main()
