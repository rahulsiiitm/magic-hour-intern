"""Generate visual showcase assets and diagrams for README documentation."""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from magic_hour_subtitles._0_media.ffmpeg import get_ffmpeg_exe

from magic_hour_subtitles._3_creative.typography.typography import load_font, FONT_REGISTRY, FONTS_DIR

OUTPUT_DIR = Path(__file__).resolve().parents[2] / "docs" / "images"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def create_gradient(width: int, height: int, top_color: tuple[int, int, int], bot_color: tuple[int, int, int]) -> Image.Image:
    base = Image.new("RGBA", (width, height), top_color + (255,))
    draw = ImageDraw.Draw(base)
    for y in range(height):
        r = int(top_color[0] + (bot_color[0] - top_color[0]) * (y / height))
        g = int(top_color[1] + (bot_color[1] - top_color[1]) * (y / height))
        b = int(top_color[2] + (bot_color[2] - top_color[2]) * (y / height))
        draw.line([(0, y), (width, y)], fill=(r, g, b, 255))
    return base


def draw_rounded_card(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int, int, int],
    radius: int,
    fill: tuple[int, int, int, int],
    outline: tuple[int, int, int, int] | None = None,
    width: int = 1,
):
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)


def get_font(key_or_path: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        if key_or_path in FONT_REGISTRY:
            return load_font(key_or_path, size)
    except Exception:
        pass
    # Fallback to direct path or standard font
    try:
        font_file = FONTS_DIR / key_or_path
        if font_file.exists():
            return ImageFont.truetype(str(font_file), size)
    except Exception:
        pass
    try:
        # Search anywhere in FONTS_DIR
        for p in FONTS_DIR.rglob("*.ttf"):
            if key_or_path.lower() in p.name.lower():
                return ImageFont.truetype(str(p), size)
    except Exception:
        pass
    return ImageFont.load_default()


def render_hero_banner():
    width, height = 1200, 480
    img = create_gradient(width, height, (15, 17, 23), (8, 9, 13))
    draw = ImageDraw.Draw(img)

    # Subtle background grid & glowing accents
    accent = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    acc_draw = ImageDraw.Draw(accent)
    acc_draw.ellipse([(-100, -100), (450, 450)], fill=(59, 130, 246, 28))
    acc_draw.ellipse([(850, 150), (1350, 650)], fill=(239, 68, 68, 25))
    accent = accent.filter(ImageFilter.GaussianBlur(80))
    img = Image.alpha_composite(img, accent)
    draw = ImageDraw.Draw(img)

    # Grid lines
    for x in range(0, width, 60):
        draw.line([(x, 0), (x, height)], fill=(255, 255, 255, 6))
    for y in range(0, height, 60):
        draw.line([(0, y), (width, y)], fill=(255, 255, 255, 6))

    font_display = get_font("Anton-Regular.ttf", 64)
    font_sub = get_font("Inter_24pt-SemiBold.ttf", 26)
    font_body = get_font("Inter_24pt-Regular.ttf", 18)
    font_tag = get_font("Inter_24pt-SemiBold.ttf", 13)

    # Badge: SCENE-AWARE CAPTION ENGINE
    draw_rounded_card(draw, (70, 68, 350, 102), radius=17, fill=(30, 41, 59, 200), outline=(59, 130, 246, 120), width=1)
    draw.text((88, 77), "✦  SCENE-AWARE CAPTION ENGINE", fill=(147, 197, 253), font=font_tag)

    # Main Title
    draw.text((70, 125), "MAGIC HOUR CAPTIONS", fill=(255, 255, 255), font=font_display)

    # Subtitle
    draw.text((70, 215), "Deterministic, Production-Grade Subtitle Synthesis", fill=(226, 232, 240), font=font_sub)
    draw.text((70, 260), "Turns talking video into frame-accurate, artistically designed captions with", fill=(148, 163, 184), font=font_body)
    draw.text((70, 288), "speech alignment, face-aware placement, and reproducible CreativePlans.", fill=(148, 163, 184), font=font_body)

    # Feature badges
    features = [
        ("🎯 Face-Side Placement", (59, 130, 246)),
        ("⚡ Acoustic Prosody", (239, 68, 68)),
        ("🔒 Sealed CreativePlan", (34, 197, 94)),
        ("🎬 Frame-Exact H.264", (168, 85, 247)),
    ]
    cur_x = 70
    for label, col in features:
        bbox = font_tag.getbbox(label)
        bw = (bbox[2] - bbox[0]) + 28
        draw_rounded_card(draw, (cur_x, 345, cur_x + bw, 380), radius=10, fill=(col[0], col[1], col[2], 30), outline=(col[0], col[1], col[2], 120))
        draw.text((cur_x + 14, 353), label, fill=(241, 245, 249), font=font_tag)
        cur_x += bw + 14

    # Right side: Visual video preview mockup card
    card_x0, card_y0, card_x1, card_y1 = 780, 50, 1140, 420
    draw_rounded_card(draw, (card_x0, card_y0, card_x1, card_y1), radius=16, fill=(18, 22, 34, 230), outline=(71, 85, 105, 100), width=1)

    # Inner video frame
    vf_x0, vf_y0, vf_x1, vf_y1 = card_x0 + 16, card_y0 + 16, card_x1 - 16, card_y1 - 16
    draw_rounded_card(draw, (vf_x0, vf_y0, vf_x1, vf_y1), radius=12, fill=(10, 13, 20, 255))

    # Face detection box in the mock video frame
    face_x0, face_y0, face_x1, face_y1 = vf_x0 + 85, vf_y0 + 50, vf_x0 + 240, vf_y0 + 210
    draw_rounded_card(draw, (face_x0, face_y0, face_x1, face_y1), radius=8, fill=(0, 0, 0, 0), outline=(59, 130, 246, 180), width=2)
    draw_rounded_card(draw, (face_x0, face_y0 - 22, face_x0 + 85, face_y0), radius=4, fill=(59, 130, 246, 220))
    draw.text((face_x0 + 6, face_y0 - 18), "FACE 98.4%", fill=(255, 255, 255), font=get_font("Inter_24pt-SemiBold.ttf", 10))

    # Speaker silhouette placeholder inside face box
    cx, cy = (face_x0 + face_x1) // 2, (face_y0 + face_y1) // 2
    draw.ellipse([(cx - 38, cy - 38), (cx + 38, cy + 38)], fill=(30, 41, 59, 200))
    draw.ellipse([(cx - 22, cy - 22), (cx + 22, cy + 22)], fill=(51, 65, 85, 220))

    # Face-side caption block placed beside the face
    cap_x0, cap_y0 = face_x1 + 12, face_y0 + 60
    draw_rounded_card(draw, (cap_x0 - 8, cap_y0 - 6, vf_x1 - 12, cap_y0 + 64), radius=6, fill=(0, 0, 0, 180), outline=(239, 68, 68, 120))
    font_cap_sup = get_font("Inter_24pt-SemiBold.ttf", 14)
    font_cap_key = get_font("Anton-Regular.ttf", 22)
    draw.text((cap_x0, cap_y0), "NEVER STOP", fill=(255, 255, 255), font=font_cap_sup)
    draw.text((cap_x0, cap_y0 + 20), "CREATING", fill=(255, 43, 0), font=font_cap_key)

    # Safe margin indicator lines (dashed or subtle)
    draw.line([(vf_x0 + 15, vf_y1 - 35), (vf_x1 - 15, vf_y1 - 35)], fill=(34, 197, 94, 90), width=1)
    draw.text((vf_x0 + 20, vf_y1 - 30), "Platform Safe Margin (TikTok / Reels)", fill=(34, 197, 94, 180), font=get_font("Inter_24pt-Regular.ttf", 9))

    # Bottom status bar in card
    draw.text((card_x0 + 20, card_y1 - 12), "• SEEDED REPRODUCIBLE PIPELINE", fill=(100, 116, 139), font=get_font("Inter_24pt-SemiBold.ttf", 9))

    img.save(OUTPUT_DIR / "magic_hour_hero.png", "PNG")
    print("Saved magic_hour_hero.png")


# Template examples are real production renders: each template runs through
# the CLI on a plain synthetic background with fixed timed words (no ASR, no
# model calls), so the README always shows what the product draws.
TEMPLATE_EXAMPLES = {
    "redline_kinetic": "Nothing in this world is impossible if you chase it",
    "sara": "The secret to quiet mastery is patience and consistency",
    "milo": "Your voice can change everything",
    "ezra": "Growth always starts with one brave decision",
    "pastor": "You can build habits that change your life",
    "glow_script": "We had this amazing feeling as a family",
    "normal-subtitle": "Clean captions that stay out of the way",
}
WORD_SECONDS = 0.32


def _render_background(path: Path, seconds: float) -> None:
    subprocess.run([get_ffmpeg_exe(), "-y", "-loglevel", "error",
                    "-f", "lavfi", "-i", f"gradients=s=1280x720:c0=0x1d2b3a:c1=0x3a2b1d:d={seconds}:speed=0.001,format=yuv420p",
                    "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo",
                    "-t", str(seconds), "-c:v", "libx264", "-c:a", "aac", "-shortest", str(path)], check=True)


def render_template_showcase(template: str, text: str, work: Path) -> None:
    words = text.split()
    timed = [{"text": w, "start": round(.3 + i * WORD_SECONDS, 2),
              "end": round(.3 + i * WORD_SECONDS + .28, 2), "confidence": .99}
             for i, w in enumerate(words)]
    seconds = math.ceil(.3 + len(words) * WORD_SECONDS + 1.5)
    source, words_path = work / f"{template}_bg.mp4", work / f"{template}.words.json"
    output = work / f"{template}.mp4"
    _render_background(source, seconds)
    words_path.write_text(json.dumps({"schema_version": "timed-words.v1", "words": timed}), encoding="utf-8")
    command = [sys.executable, "-m", "magic_hour_subtitles", str(source), "-o", str(output),
               "--timed-words", str(words_path), "--no-ai-creative", "--no-ai-vision"]
    command += (["--subtitle-mode", "normal"] if template == "normal-subtitle"
                else ["--caption-style-preset", template])
    subprocess.run(command, check=True, stdin=subprocess.DEVNULL, capture_output=True)
    # A block with an accented word (else the longest), just before it ends,
    # shows the template fully revealed.
    plan = json.loads((work / f"{template}.creative-plan.json").read_text(encoding="utf-8"))

    def accented(caption):
        return any(role != "base" for role in caption.get("word_roles") or ())

    block = max(plan["captions"], key=lambda c: (accented(c), len(c["words"])))
    frame = OUTPUT_DIR / f"template_{template.replace('-subtitle', '')}.png"
    subprocess.run([get_ffmpeg_exe(), "-y", "-loglevel", "error", "-ss", f"{block['end'] - .05:.3f}",
                    "-i", str(output), "-frames:v", "1", "-vf", "scale=900:-2", str(frame)], check=True)
    print(f"Saved {frame.name}")


def render_architecture_overview():
    width, height = 1100, 480
    img = create_gradient(width, height, (15, 17, 23), (9, 10, 14))
    draw = ImageDraw.Draw(img)

    draw_rounded_card(draw, (20, 20, width - 20, height - 20), radius=16, fill=(13, 15, 21, 240), outline=(45, 55, 72, 160), width=1)

    draw.text((50, 40), "PIPELINE ARCHITECTURE & REPLAYABLE CONTRACTS", fill=(255, 255, 255), font=get_font("Inter_24pt-Bold.ttf", 20))
    draw.text((50, 72), "Layered ownership boundaries with model-free deterministic replay via CreativePlan", fill=(148, 163, 184), font=get_font("Inter_24pt-Regular.ttf", 13))

    layers = [
        ("0. MEDIA", "FFmpeg Probe\nRational FPS\nAudio Extract", (59, 130, 246)),
        ("1. VISION", "YuNet Faces\nOccupancyTrack\nContent Profile", (16, 185, 129)),
        ("2. SPEECH", "Faster-Whisper\nDrift-Guard Align\nAcoustic Prosody", (245, 158, 11)),
        ("3. CREATIVE", "Template Registry\nPlacement Planner\nSealed Plan", (239, 68, 68)),
        ("4. LAYOUT", "Text Measure\nFit & Geometry\nKeyframe Reveal", (168, 85, 247)),
        ("5. RENDER", "Pixel Blending\nCompositor\nH.264 Export", (236, 72, 153)),
    ]

    box_w = 145
    box_h = 170
    start_x = 55
    y_top = 135

    font_l_title = get_font("Inter_24pt-Bold.ttf", 14)
    font_l_body = get_font("Inter_24pt-Regular.ttf", 11)
    font_arrow = get_font("Inter_24pt-Bold.ttf", 18)

    for i, (title, desc, col) in enumerate(layers):
        bx = start_x + i * (box_w + 22)
        # Card box
        draw_rounded_card(draw, (bx, y_top, bx + box_w, y_top + box_h), radius=12, fill=(col[0], col[1], col[2], 25), outline=(col[0], col[1], col[2], 140), width=1)
        # Header inside card
        draw_rounded_card(draw, (bx, y_top, bx + box_w, y_top + 38), radius=12, fill=(col[0], col[1], col[2], 50))
        draw.text((bx + 14, y_top + 10), title, fill=(255, 255, 255), font=font_l_title)

        # Lines of description
        lines = desc.split("\n")
        for li, line in enumerate(lines):
            draw.text((bx + 14, y_top + 55 + li * 24), "• " + line, fill=(226, 232, 240), font=font_l_body)

        # Arrow to next
        if i < len(layers) - 1:
            draw.text((bx + box_w + 5, y_top + box_h // 2 - 10), "➔", fill=(100, 116, 139), font=font_arrow)

    # Replay Loop annotation banner at bottom
    draw_rounded_card(draw, (55, 340, width - 55, 420), radius=12, fill=(30, 41, 59, 140), outline=(59, 130, 246, 100), width=1)
    draw.text((75, 355), "⚡ REPLAYABLE CREATIVE PLAN (creative-plan.json)", fill=(147, 197, 253), font=get_font("Inter_24pt-Bold.ttf", 13))
    draw.text((75, 380), "Seals every typography, timing, placement, and motion decision. Replaying skips inference models entirely (0 GPU/ASR/LLM overhead).", fill=(203, 213, 225), font=get_font("Inter_24pt-Regular.ttf", 12))

    img.save(OUTPUT_DIR / "architecture_overview.png", "PNG")
    print("Saved architecture_overview.png")


if __name__ == "__main__":
    render_hero_banner()
    with tempfile.TemporaryDirectory() as work:
        for template, text in TEMPLATE_EXAMPLES.items():
            render_template_showcase(template, text, Path(work))
    render_architecture_overview()
    print("All README assets generated successfully in docs/images/")
