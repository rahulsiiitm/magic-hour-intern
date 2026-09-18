"""Generate visual comparison previews for Podcast Speaker-Relative Placement V2."""

from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src._0_media import get_video_info
from src.core.models import LayoutConfig, StyleConfig, VideoInfo, FontRole
from src._4_layout.layout import LayoutEngine
from src._3_creative.placement.podcast_placement import (
    PodcastPlacementPlanner,
    PodcastStabilityConfig,
)
from src._3_creative.typography.typography import resolve_font_pair
from scripts.evaluate_podcast_placement_v2 import (
    build_probe_captions,
    get_cached_vision_analyses,
)


def generate_previews():
    video_path = Path("assets/inputs/tom_holland_social_anxiety_01.mp4")
    words_file = Path("tests/fixtures/tom_holland_words.json")
    out_dir = Path("outputs/podcast_placement_v2/previews")
    out_dir.mkdir(parents=True, exist_ok=True)

    video_info = get_video_info(str(video_path))
    analyses = get_cached_vision_analyses(video_path, video_info, fps=2.0)

    import json
    from src.core.models import Word
    with open(words_file, "r") as f:
        words = [Word(w["text"], float(w["start"]), float(w["end"])) for w in json.load(f)]

    plans = build_probe_captions(video_info, words)

    resolved = resolve_font_pair("podcast_editorial")
    style = StyleConfig(
        font_path=str(resolved.primary_font.path),
        editorial_font_path=str(resolved.highlight_font.path),
        font_pair="podcast_editorial",
        font_size=42,
        editorial_word_limit=2,
        style_v3=True,
    )
    layout = LayoutConfig(margin_x=80, margin_y=60)
    engine = LayoutEngine(video_info, style, layout)

    planner = PodcastPlacementPlanner(
        video_info, layout, stability=PodcastStabilityConfig(enable_v2=True)
    )
    placements, decisions = planner.plan_placements(plans, analyses, engine)

    # Key timestamps to sample:
    # 1. ~3.5s: Solo Tom on left
    # 2. ~25.0s: Two-shot interview
    # 3. ~36.0s: Return to Solo Tom
    sample_indices = [3, 22, 31]

    cap = cv2.VideoCapture(str(video_path))
    fps = video_info.fps

    font_main = ImageFont.truetype(str(resolved.primary_font.path), 38)
    font_accent = ImageFont.truetype(str(resolved.highlight_font.path), 52)
    font_meta = ImageFont.truetype(str(resolved.primary_font.path), 24)

    preview_paths = []

    for idx in sample_indices:
        if idx >= len(plans):
            continue
        plan = plans[idx]
        placement = placements[idx].placement
        decision = decisions[idx]

        target_time = (plan.caption.start + plan.caption.end) / 2.0
        frame_no = int(target_time * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
        ret, frame = cap.read()
        if not ret:
            continue

        # Convert to PIL for crisp typography drawing
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        draw = ImageDraw.Draw(pil_img, "RGBA")

        # Draw speaker face indicator if available
        for f in planner.v1_samples(plan, analyses):
            for fb in getattr(f, "face_boxes", ()):
                fx0, fy0 = int(fb[0] * video_info.width), int(fb[1] * video_info.height)
                fx1, fy1 = int(fb[2] * video_info.width), int(fb[3] * video_info.height)
                draw.rectangle([fx0, fy0, fx1, fy1], outline=(0, 255, 200, 180), width=3)
                draw.text((fx0, max(0, fy0 - 28)), "DETECTED SPEAKER", fill=(0, 255, 200, 240), font=font_meta)

        # Draw caption container box
        cx, cy, cw, ch = placement.x, placement.y, placement.width, placement.height
        pad = 16
        draw.rounded_rectangle(
            [cx - pad, cy - pad, cx + cw + pad, cy + ch + pad],
            radius=12,
            fill=(10, 12, 18, 210),
            outline=(255, 215, 0, 220),
            width=2,
        )

        # Draw caption tokens with Typography Contract
        # Draw words with natural spacing
        cur_x = cx
        for w_idx, word in enumerate(plan.caption.words):
            role = engine._font_role(plan, w_idx)
            is_accent = (role == FontRole.HIGHLIGHT)
            fnt = font_accent if is_accent else font_main
            color = (255, 225, 80, 255) if is_accent else (255, 255, 255, 255)
            text_str = word.text if is_accent else word.text.upper()
            draw.text((cur_x, cy + (ch - fnt.getbbox(text_str)[3]) // 2), text_str, fill=color, font=fnt)
            cur_x += int(fnt.getlength(text_str)) + 14

        # Draw metadata header banner
        header_text = (
            f"V2 SPEAKER-RELATIVE | Anchor: {decision.final_placement} | "
            f"Speaker: {decision.active_speaker_id.upper()} (conf {decision.confidence:.2f}) | "
            f"Time: {plan.caption.start:.1f}s-{plan.caption.end:.1f}s"
        )
        draw.rectangle([0, 0, video_info.width, 50], fill=(0, 0, 0, 220))
        draw.text((30, 12), header_text, fill=(255, 255, 255, 255), font=font_meta)

        out_name = f"preview_shot_{decision.shot_id}_{decision.final_placement}_{idx}.jpg"
        out_path = out_dir / out_name
        pil_img.save(str(out_path), quality=92)
        preview_paths.append(out_path)
        print(f"Saved preview frame: {out_path}")

    cap.release()
    return preview_paths


if __name__ == "__main__":
    generate_previews()
