"""Render a deterministic saved-plan fixture, without hosted inference or ASR.

This verifies integration and media output, not a model's artistic quality.
"""
import json
from pathlib import Path

import cv2
from PIL import Image

from magic_hour_subtitles._3_creative.planning.caption_analysis import analyze_captions
from magic_hour_subtitles._5_render.compositor import compose
from magic_hour_subtitles._3_creative.planning.creative_planning.contracts import VERSION
from magic_hour_subtitles._3_creative.planning.creative_planning.runtime import fingerprint, fixed_placements, run_contextual_planning
from magic_hour_subtitles._0_media.ffmpeg import run_ffmpeg
from magic_hour_subtitles._4_layout.layout import LayoutEngine, resolve_visual_config
from magic_hour_subtitles.core.models import Caption, LayoutConfig, PipelineConfig, StyleConfig, VideoInfo, Word
from magic_hour_subtitles.core.contracts import CaptionStyleMode


def main():
    root = Path("outputs/creative_planning/replay_demo")
    root.mkdir(parents=True, exist_ok=True)
    source = root / "source.mp4"
    video = VideoInfo(1280, 720, 30, 6)
    run_ffmpeg("-y", "-f", "lavfi", "-i", "color=c=0x161b22:s=1280x720:r=30:d=6",
               "-c:v", "libx264", "-pix_fmt", "yuv420p", str(source))
    style, layout = resolve_visual_config(video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), LayoutConfig(position="center"))
    plans = analyze_captions([Caption([Word(token, start + i*.45, start + (i+1)*.45)
                                      for i, token in enumerate(text.split())])
                              for start, text in [(0,"This changes everything"), (2,"Remember this feeling"), (4,"We can begin")]])
    placements = fixed_placements(plans, video, style, layout)
    states = LayoutEngine(video, style, layout).build_dynamic_states(plans, placements)
    compose(source, root / "baseline.mp4", states, video, style)
    direction = dict(fonts=["manrope_extra_bold", "italianno_regular", "great_vibes_regular"],
                     palette=["#FFFFFF", "#EADC52"], mood="fixture")
    treatments = [dict(caption_id=i, emphasis=[2], body_font="manrope_extra_bold", accent_font=font,
                       body_color="#FFFFFF", accent_color="#EADC52" if i==0 else "#FFFFFF",
                       scale=1.4, composition="inline", anchor="center", uppercase=i==0,
                       animation="subtle", reason="Offline renderer fixture", evidence=[])
                  for i,font in enumerate(direction["fonts"])]
    plan_path = root / "fixture-plan.json"
    plan_path.write_text(json.dumps(dict(version=VERSION, fingerprint=fingerprint(source, plans),
                                        direction=direction, treatments=treatments), indent=2), encoding="utf-8")
    config = PipelineConfig(source, root / "contextual.mp4", style, layout, creative_plan=plan_path)
    generated, _, report = run_contextual_planning(config, source, video, plans, states, placements, style, layout)
    assert report["validation"]["applied"] == [0,1,2], report
    compose(source, config.output_video, generated, video, style)
    for output in (root / "baseline.mp4", config.output_video):
        run_ffmpeg("-v", "error", "-i", str(output), "-f", "null", "-")
        capture = cv2.VideoCapture(str(output))
        assert (int(capture.get(3)),int(capture.get(4)),int(capture.get(7))) == (1280,720,180)
        capture.release()
    from magic_hour_subtitles._5_render.renderer import SubtitleRenderer
    renderer = SubtitleRenderer(video, style)
    board = Image.new("RGBA", (1280, 1080), "#161b22")
    for i in range(3):
        state = next(s for s in reversed(generated) if i*2 <= s.start < i*2+2)
        frame = Image.new("RGBA", (1280,720), "#161b22")
        frame.alpha_composite(renderer.render(state))
        frame.thumbnail((640,360))
        board.paste(frame, (320,i*360))
    board.convert("RGB").save(root / "review.jpg")
    (root / "verification.json").write_text(json.dumps(dict(live_inference=False,
        source="hand-authored fixture plan", applied=report["validation"]["applied"],
        frames=180, width=1280, height=720, fully_decoded=True),indent=2),encoding="utf-8")


if __name__ == "__main__":
    main()
