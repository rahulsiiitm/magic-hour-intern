"""Generate visual showcase assets and diagrams for README documentation."""
from __future__ import annotations

import math
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter, ImageFont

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


def render_redline_showcase():
    width, height = 900, 520
    img = create_gradient(width, height, (18, 18, 24), (10, 10, 14))
    draw = ImageDraw.Draw(img)

    # Card border
    draw_rounded_card(draw, (20, 20, width - 20, height - 20), radius=16, fill=(15, 17, 23, 240), outline=(45, 55, 72, 160), width=1)

    # Template header bar
    draw.text((50, 46), "TEMPLATE: REDLINE KINETIC", fill=(255, 255, 255), font=get_font("Inter_24pt-Bold.ttf", 20))
    draw_rounded_card(draw, (360, 44, 470, 72), radius=10, fill=(239, 68, 68, 40), outline=(239, 68, 68, 160))
    draw.text((375, 50), "REVISION 8", fill=(252, 165, 165), font=get_font("Inter_24pt-SemiBold.ttf", 12))

    draw.text((50, 80), "Face-side kinetic support with highest-acoustic-beat motorsport red emphasis", fill=(148, 163, 184), font=get_font("Inter_24pt-Regular.ttf", 14))

    # Preview canvas area (simulating video frame 16:9)
    pv_x0, pv_y0, pv_x1, pv_y1 = 50, 120, width - 50, height - 60
    draw_rounded_card(draw, (pv_x0, pv_y0, pv_x1, pv_y1), radius=12, fill=(6, 7, 10, 255), outline=(30, 41, 59, 200))

    # Face anchor mock on left side
    face_cx, face_cy = pv_x0 + 160, pv_y0 + 150
    draw.ellipse([(face_cx - 65, face_cy - 65), (face_cx + 65, face_cy + 65)], fill=(24, 30, 45, 200))
    draw.ellipse([(face_cx - 40, face_cy - 40), (face_cx + 40, face_cy + 40)], fill=(37, 47, 69, 230))
    draw_rounded_card(draw, (face_cx - 80, face_cy - 85, face_cx + 80, face_cy + 85), radius=8, fill=(0, 0, 0, 0), outline=(59, 130, 246, 120), width=1)
    draw.text((face_cx - 72, face_cy - 80), "Speaker (Anchor)", fill=(147, 197, 253, 180), font=get_font("Inter_24pt-Regular.ttf", 10))

    # Captions placed beside face (middle-right)
    font_support = get_font("Inter_24pt-Bold.ttf", 44)
    font_hero = get_font("Anton-Regular.ttf", 64)

    cap_x = pv_x0 + 340
    cap_y = pv_y0 + 100

    draw.text((cap_x, cap_y), "WHEN YOU FIND", fill=(255, 255, 255), font=font_support)
    draw.text((cap_x, cap_y + 54), "YOUR", fill=(255, 255, 255), font=font_support)
    # Redline emphasis word in Motorsport Red (#FF2B00)
    draw.text((cap_x + 155, cap_y + 40), "PASSION", fill=(255, 43, 0), font=font_hero)
    draw.text((cap_x, cap_y + 120), "EVERYTHING CHANGES", fill=(255, 255, 255), font=font_support)

    # Annotations
    draw.line([(cap_x + 360, cap_y + 70), (cap_x + 420, cap_y + 40)], fill=(239, 68, 68, 200), width=2)
    draw.text((cap_x + 320, cap_y + 20), "Acoustic Beat (#FF2B00)", fill=(252, 165, 165), font=get_font("Inter_24pt-SemiBold.ttf", 11))

    # Bottom safe area line
    draw.line([(pv_x0 + 20, pv_y1 - 30), (pv_x1 - 20, pv_y1 - 30)], fill=(34, 197, 94, 70), width=1)
    draw.text((pv_x0 + 30, pv_y1 - 24), "Safe Area Boundary (TikTok / Instagram Reels / YouTube Shorts)", fill=(34, 197, 94, 160), font=get_font("Inter_24pt-Regular.ttf", 10))

    img.save(OUTPUT_DIR / "template_redline_kinetic.png", "PNG")
    print("Saved template_redline_kinetic.png")


def render_sara_showcase():
    width, height = 900, 520
    img = create_gradient(width, height, (18, 19, 24), (10, 11, 15))
    draw = ImageDraw.Draw(img)

    draw_rounded_card(draw, (20, 20, width - 20, height - 20), radius=16, fill=(16, 17, 23, 240), outline=(45, 55, 72, 160), width=1)

    draw.text((50, 46), "TEMPLATE: SARA", fill=(255, 255, 255), font=get_font("Inter_24pt-Bold.ttf", 20))
    draw_rounded_card(draw, (235, 44, 345, 72), radius=10, fill=(168, 85, 247, 40), outline=(168, 85, 247, 160))
    draw.text((250, 50), "REVISION 3", fill=(233, 213, 255), font=get_font("Inter_24pt-SemiBold.ttf", 12))

    draw.text((50, 80), "IM Fell English serif with soft grey haze, black bloom, balanced rows and per-word reveal", fill=(148, 163, 184), font=get_font("Inter_24pt-Regular.ttf", 14))

    pv_x0, pv_y0, pv_x1, pv_y1 = 50, 120, width - 50, height - 60
    draw_rounded_card(draw, (pv_x0, pv_y0, pv_x1, pv_y1), radius=12, fill=(8, 9, 12, 255), outline=(30, 41, 59, 200))

    # Centered reading line position
    font_sara = get_font("IMFeENrm28P.ttf", 46)

    # Create soft glow / haze layer
    haze = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    h_draw = ImageDraw.Draw(haze)

    text_line1 = "The secret to quiet mastery"
    text_line2 = "is patience and consistency"

    cx = width // 2
    # Measure
    bbox1 = font_sara.getbbox(text_line1)
    w1 = bbox1[2] - bbox1[0]
    bbox2 = font_sara.getbbox(text_line2)
    w2 = bbox2[2] - bbox2[0]

    y1 = pv_y0 + 110
    y2 = pv_y0 + 175

    # Bloom shadows
    for dx, dy in [(-2, -2), (2, -2), (-2, 2), (2, 2), (0, 3)]:
        h_draw.text((cx - w1 // 2 + dx, y1 + dy), text_line1, fill=(0, 0, 0, 180), font=font_sara)
        h_draw.text((cx - w2 // 2 + dx, y2 + dy), text_line2, fill=(0, 0, 0, 180), font=font_sara)

    haze = haze.filter(ImageFilter.GaussianBlur(4))
    img = Image.alpha_composite(img, haze)
    draw = ImageDraw.Draw(img)

    # Main text in warm off-white
    draw.text((cx - w1 // 2, y1), text_line1, fill=(248, 250, 252), font=font_sara)
    draw.text((cx - w2 // 2, y2), text_line2, fill=(248, 250, 252), font=font_sara)

    # Subtitle reading-line anchor annotation
    draw.line([(cx - 280, y1 - 25), (cx + 280, y1 - 25)], fill=(168, 85, 247, 90), width=1)
    draw.text((cx - 110, y1 - 42), "Reading Line Anchor (Top 62%)", fill=(216, 180, 254), font=get_font("Inter_24pt-SemiBold.ttf", 11))

    # Bottom safe area line
    draw.line([(pv_x0 + 20, pv_y1 - 30), (pv_x1 - 20, pv_y1 - 30)], fill=(34, 197, 94, 70), width=1)
    draw.text((pv_x0 + 30, pv_y1 - 24), "Balanced Rows (60% width target) • Natural Clause Chunking", fill=(148, 163, 184), font=get_font("Inter_24pt-Regular.ttf", 10))

    img.save(OUTPUT_DIR / "template_sara.png", "PNG")
    print("Saved template_sara.png")


def render_milo_showcase():
    width, height = 900, 520
    img = create_gradient(width, height, (18, 18, 24), (10, 10, 14))
    draw = ImageDraw.Draw(img)

    draw_rounded_card(draw, (20, 20, width - 20, height - 20), radius=16, fill=(16, 17, 23, 240), outline=(45, 55, 72, 160), width=1)

    draw.text((50, 46), "TEMPLATE: MILO", fill=(255, 255, 255), font=get_font("Inter_24pt-Bold.ttf", 20))
    draw_rounded_card(draw, (240, 44, 385, 72), radius=10, fill=(234, 179, 8, 40), outline=(234, 179, 8, 160))
    draw.text((255, 50), "DIFFERENCE BLEND", fill=(254, 240, 138), font=get_font("Inter_24pt-SemiBold.ttf", 11))

    draw.text((50, 80), "Lobster script support over an Anton anchor keyword with video difference blend inversion", fill=(148, 163, 184), font=get_font("Inter_24pt-Regular.ttf", 14))

    pv_x0, pv_y0, pv_x1, pv_y1 = 50, 120, width - 50, height - 60
    draw_rounded_card(draw, (pv_x0, pv_y0, pv_x1, pv_y1), radius=12, fill=(10, 12, 16, 255), outline=(30, 41, 59, 200))

    # Mock video background behind the text with lighter background on one side to demo difference blend
    mock_bg = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    mb_draw = ImageDraw.Draw(mock_bg)
    # Bright patch simulating speaker shirt or background object
    mb_draw.rectangle([pv_x0 + 440, pv_y0 + 130, pv_x0 + 640, pv_y0 + 260], fill=(220, 225, 235, 255))
    mb_draw.rectangle([pv_x0 + 220, pv_y0 + 130, pv_x0 + 440, pv_y0 + 260], fill=(30, 35, 45, 255))

    font_lobster = get_font("Lobster-Regular.ttf", 46)
    font_anton = get_font("Anton-Regular.ttf", 74)

    cx = width // 2
    support_text = "making words"
    anchor_text = "STAND OUT"

    sb = font_lobster.getbbox(support_text)
    sw = sb[2] - sb[0]

    ab = font_anton.getbbox(anchor_text)
    aw = ab[2] - ab[0]

    y_sup = pv_y0 + 75
    y_anc = pv_y0 + 140

    # Draw Lobster support
    draw.text((cx - sw // 2, y_sup), support_text, fill=(255, 255, 255), font=font_lobster)

    # For the anchor word, show difference blending simulation
    # White over dark turns white; white over light turns dark inverted
    # Half of STAND OUT is on dark (white letters), half on light (black letters)
    draw.text((cx - aw // 2, y_anc), anchor_text, fill=(255, 255, 255), font=font_anton)
    # Invert on the light patch
    draw_rounded_card(draw, (pv_x0 + 460, y_anc + 5, pv_x0 + 710, y_anc + 75), radius=4, fill=(240, 244, 248, 255))
    draw.text((cx - aw // 2, y_anc), anchor_text, fill=(15, 17, 23), font=font_anton)

    # Difference blend indicator
    draw.line([(pv_x0 + 460, y_anc - 15), (pv_x0 + 460, y_anc + 95)], fill=(234, 179, 8, 200), width=2)
    draw.text((pv_x0 + 465, y_anc - 30), "Difference Inversion Boundary", fill=(254, 240, 138), font=get_font("Inter_24pt-SemiBold.ttf", 11))

    # Safe line
    draw.line([(pv_x0 + 20, pv_y1 - 30), (pv_x1 - 20, pv_y1 - 30)], fill=(34, 197, 94, 70), width=1)
    draw.text((pv_x0 + 30, pv_y1 - 24), "Milo Revision 5 • Keyword Difference Blend • Solid White Lobster Support", fill=(148, 163, 184), font=get_font("Inter_24pt-Regular.ttf", 10))

    img.save(OUTPUT_DIR / "template_milo.png", "PNG")
    print("Saved template_milo.png")


def render_normal_showcase():
    width, height = 900, 520
    img = create_gradient(width, height, (18, 18, 24), (10, 10, 14))
    draw = ImageDraw.Draw(img)

    draw_rounded_card(draw, (20, 20, width - 20, height - 20), radius=16, fill=(16, 17, 23, 240), outline=(45, 55, 72, 160), width=1)

    draw.text((50, 46), "MODE: NORMAL SUBTITLES", fill=(255, 255, 255), font=get_font("Inter_24pt-Bold.ttf", 20))
    draw_rounded_card(draw, (325, 44, 435, 72), radius=10, fill=(34, 197, 94, 40), outline=(34, 197, 94, 160))
    draw.text((340, 50), "VERSION 2", fill=(187, 247, 208), font=get_font("Inter_24pt-SemiBold.ttf", 11))

    draw.text((50, 80), "Restrained body typography in Inter SemiBold at fixed phone-readable sizes with safe placement", fill=(148, 163, 184), font=get_font("Inter_24pt-Regular.ttf", 14))

    pv_x0, pv_y0, pv_x1, pv_y1 = 50, 120, width - 50, height - 60
    draw_rounded_card(draw, (pv_x0, pv_y0, pv_x1, pv_y1), radius=12, fill=(9, 10, 14, 255), outline=(30, 41, 59, 200))

    font_normal = get_font("Inter_24pt-SemiBold.ttf", 36)
    sub_text1 = "Clear, phone-readable captions"
    sub_text2 = "strictly inside platform safe zones"

    cx = width // 2
    b1 = font_normal.getbbox(sub_text1)
    w1 = b1[2] - b1[0]
    b2 = font_normal.getbbox(sub_text2)
    w2 = b2[2] - b2[0]

    y1 = pv_y1 - 150
    y2 = pv_y1 - 95

    # Contrast backing box
    pad_x, pad_y = 16, 8
    draw_rounded_card(draw, (cx - w1 // 2 - pad_x, y1 - pad_y, cx + w1 // 2 + pad_x, y1 + (b1[3] - b1[1]) + pad_y), radius=6, fill=(0, 0, 0, 160))
    draw_rounded_card(draw, (cx - w2 // 2 - pad_x, y2 - pad_y, cx + w2 // 2 + pad_x, y2 + (b2[3] - b2[1]) + pad_y), radius=6, fill=(0, 0, 0, 160))

    draw.text((cx - w1 // 2, y1), sub_text1, fill=(255, 255, 255), font=font_normal)
    draw.text((cx - w2 // 2, y2), sub_text2, fill=(255, 255, 255), font=font_normal)

    # Safe boundaries
    draw.line([(pv_x0 + 40, pv_y1 - 40), (pv_x1 - 40, pv_y1 - 40)], fill=(34, 197, 94, 120), width=1)
    draw.line([(pv_x0 + 40, pv_y0 + 40), (pv_x0 + 40, pv_y1 - 40)], fill=(34, 197, 94, 60), width=1)
    draw.line([(pv_x1 - 40, pv_y0 + 40), (pv_x1 - 40, pv_y1 - 40)], fill=(34, 197, 94, 60), width=1)
    draw.text((pv_x0 + 50, pv_y1 - 32), "Bottom-Center Safe Anchor • 5% Portrait / 6.7% Landscape Height", fill=(134, 239, 172), font=get_font("Inter_24pt-Regular.ttf", 10))

    img.save(OUTPUT_DIR / "template_normal.png", "PNG")
    print("Saved template_normal.png")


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
    render_redline_showcase()
    render_sara_showcase()
    render_milo_showcase()
    render_normal_showcase()
    render_architecture_overview()
    print("All README assets generated successfully in docs/images/")
