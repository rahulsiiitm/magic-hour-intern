"""Render the production short-editorial treatments on a neutral review plate.

Illustrative phrase timing, not ASR or a reconstruction of the source edit.
Run: python -m scripts.podcast_short_form.showcase
"""
import json
from pathlib import Path

import cv2
from PIL import Image, ImageDraw

from magic_hour_subtitles.caption_analysis import analyze_captions
from magic_hour_subtitles.caption_style_presets import apply_caption_style_preset
from magic_hour_subtitles.compositor import compose
from magic_hour_subtitles.ffmpeg import run_ffmpeg
from magic_hour_subtitles.layout import resolve_visual_config
from magic_hour_subtitles.models import Caption, LayoutConfig, StyleConfig, VideoInfo, Word
from magic_hour_subtitles.podcast_short_form import build_editorial_states
from magic_hour_subtitles.renderer import SubtitleRenderer


def main():
    root = Path("outputs/podcast_short_form_reference/shamani")
    root.mkdir(parents=True, exist_ok=True)
    video = VideoInfo(1280, 720, 30, 12)
    base, layout = resolve_visual_config(video, StyleConfig(style_v3=True),
                                        LayoutConfig(position="center", max_lines=2))
    phrases = ["anything is possible", "because nothing", "IS REAL",
               "We can make", "Remember this feeling", "your own reality"]
    plans = analyze_captions([
        Caption([Word(word, index * 2 + .2 + i * .42, index * 2 + .2 + (i + 1) * .42)
                 for i, word in enumerate(text.split())])
        for index, text in enumerate(phrases)
    ])
    plate = root / "neutral-plate.mp4"
    run_ffmpeg("-y", "-f", "lavfi", "-i", "color=c=0x12151b:s=1280x720:r=30:d=12",
               "-c:v", "libx264", "-pix_fmt", "yuv420p", str(plate))
    html = ['<!doctype html><meta charset="utf-8"><title>Short podcast editorial review</title>',
            '<style>body{background:#12151b;color:#eee;font:17px system-ui;max-width:1100px;margin:40px auto}video,img{width:100%}section{margin:50px 0}a{color:#eee}</style>',
            '<h1>Centered short podcast typography</h1><p>Production-rendered style studies. Illustrative timing on a neutral background; not a finished re-edit.</p>']
    verification = {}
    for preset, label in [("podcast-short-editorial", "Italianno — default"),
                          ("podcast-short-calligraphy", "Great Vibes — calligraphy"),
                          ("podcast-short-signature", "Parisienne — signature")]:
        style = apply_caption_style_preset(base, preset)
        states, placements, treatments = build_editorial_states(plans, video, style, layout)
        output = root / f"{preset}.mp4"
        compose(plate, output, states, video, style)
        run_ffmpeg("-v", "error", "-i", str(output), "-f", "null", "-")
        cap = cv2.VideoCapture(str(output))
        metadata = dict(width=int(cap.get(3)), height=int(cap.get(4)), fps=cap.get(5), frames=int(cap.get(7)))
        cap.release()
        assert metadata == dict(width=1280, height=720, fps=30, frames=360)
        renderer = SubtitleRenderer(video, style)
        board = Image.new("RGB", (1280, 1140), "#12151b")
        for i, plan in enumerate(plans):
            state = next(s for s in reversed(states) if plan.caption.start <= s.start < plan.caption.end)
            picture = Image.new("RGBA", (1280, 720), "#12151b")
            picture.alpha_composite(renderer.render(state))
            picture.thumbnail((640, 360))
            x, y = i % 2 * 640, i // 2 * 380
            board.paste(picture, (x, y))
            ImageDraw.Draw(board).text((x + 12, y + 355), treatments[i]["treatment"], fill="white")
        board.save(root / f"{preset}.jpg")
        verification[preset] = dict(media=metadata, fully_decoded=True, treatments=treatments)
        html.append(f'<section><h2>{label}</h2><video controls src="{preset}.mp4"></video><img src="{preset}.jpg"></section>')
    (root / "verification.json").write_text(json.dumps(verification, indent=2), encoding="utf-8")
    (root / "index.html").write_text("".join(html), encoding="utf-8")


if __name__ == "__main__":
    main()
