"""Review creative styling by invoking the normal production pipeline twice.

This module contains no styling, layout, animation, or subtitle rendering logic.
JSON records are observations of completed production runs, not replay inputs.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from magic_hour_subtitles._0_media.ffmpeg import get_video_info
from magic_hour_subtitles.core.models import LayoutConfig, PipelineConfig, StyleConfig
from magic_hour_subtitles.pipeline import run_pipeline
from magic_hour_subtitles._3_creative.style.content_style_policies import ContentCategory, PodcastFormat
from magic_hour_subtitles.core.contracts import CaptionStyleMode


def record_run(
    source: Path,
    output: Path,
    category: ContentCategory,
    creative: bool,
    podcast_format: PodcastFormat | None = None,
):
    info = get_video_info(source)
    config = PipelineConfig(
        input_video=source, output_video=output,
        style=StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC),
        layout=LayoutConfig(position="bottom-center-safe", margin_x=int(info.width * .1),
                            margin_y=int(info.height * .05)),
        content_category=category, creative_style=creative,
        caption_diagnostics=True, export_srt=True, whisper_model="small.en",
        whisper_device="cpu", whisper_compute_type="int8",
        podcast_format=podcast_format,
        ai_creative=False,
    )
    observed = []
    run_pipeline(config, diagnostics_callback=observed.append)
    diagnostic = observed[0]
    # All fields are typed production data. No substitute captions or dimensions.
    record = asdict(diagnostic)
    output.with_suffix(".json").write_text(
        json.dumps(record, indent=2, default=lambda o: list(o) if isinstance(o, (set, frozenset)) else getattr(o, "value", str(o))),
        encoding="utf-8",
    )
    return diagnostic


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--category", choices=[c.value for c in ContentCategory], required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--creative-only", action="store_true")
    parser.add_argument(
        "--podcast-format",
        choices=[format_.value for format_ in PodcastFormat],
        help="Override duration routing for a podcast/talking-head review render.",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    modes = (True,) if args.creative_only else (False, True)
    runs = {}
    for creative in modes:
        name = "creative" if creative else "legacy"
        runs[name] = record_run(
            args.input,
            args.output_dir / f"{name}.mp4",
            ContentCategory(args.category),
            creative,
            PodcastFormat(args.podcast_format) if args.podcast_format else None,
        )
    if len(runs) == 2:
        legacy, creative = runs["legacy"], runs["creative"]
        captions = lambda d: [(p.caption.text, p.caption.start, p.caption.end) for p in d.caption_plans]
        anchors = lambda d: [(p.placement.name, p.placement.x, p.placement.y) for p in d.placement_plans]
        comparison = {"same_captions_and_timing": captions(legacy) == captions(creative),
                      "same_anchors_and_base_coordinates": anchors(legacy) == anchors(creative)}
        (args.output_dir / "comparison.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")
        # A synchronized viewer of the final encoded outputs; no renderer fork.
        (args.output_dir / "index.html").write_text('''<!doctype html><meta charset="utf-8">
<title>Production creative style comparison</title>
<style>body{background:#151515;color:white;font:16px system-ui}main{display:flex;gap:16px}
video{max-width:46vw;max-height:82vh}button{padding:10px;margin:10px}</style>
<h1>Same production pipeline: legacy / creative</h1><button onclick="toggle()">Play / pause both</button>
<main><section>Legacy V3<br><video src="legacy.mp4" controls></video></section>
<section>Creative V1<br><video src="creative.mp4" controls muted></video></section></main>
<p><a href="comparison.json">Timing and placement comparison</a> ·
<a href="creative.json">Production diagnostics</a></p>
<script>const vs=[...document.querySelectorAll('video')];
function toggle(){const t=vs[0].currentTime,p=vs[0].paused;vs.forEach(v=>{v.currentTime=t;p?v.play():v.pause()})}
vs[0].addEventListener('seeked',()=>{if(Math.abs(vs[1].currentTime-vs[0].currentTime)>.1)vs[1].currentTime=vs[0].currentTime});</script>
''', encoding="utf-8")


if __name__ == "__main__":
    main()
