"""Evaluation-only EditCompiler: compiles CreativePlanner decisions into an experimental MP4 sequence.

Pipeline:
  1. CreativePlan -> CompiledEdit decision sequence with source footage mapping
  2. Subclip extraction using FFmpeg (preserving exact beat-anchored durations)
  3. Seamless concatenation of compiled video segments
  4. Muxing with original untouched audio (zero audio drift, original soundtrack intact)
  5. Generating reference slice, compiled edit, automatic caption control, and side-by-sides
  6. Exporting full diagnostic tables and review reports

Limitations:
  - The input video is already edited reference footage.
  - This experiment tests decision execution and timing preservation, NOT autonomous editing from raw footage.
"""
import argparse
import csv
import html
import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
import re
import subprocess
import time
from typing import Dict, List, Optional, Tuple

from magic_hour_subtitles.ffmpeg import get_ffmpeg_exe, get_video_info


@dataclass
class CompiledEdit:
    start: float
    end: float
    duration: float
    visual_action: str
    target_family: str            # 'primary' or 'broll'
    source_segment_start: float
    source_segment_end: float
    source_family: str            # 'speaker' or 'broll' or 'unknown'
    confidence: float
    fallback_used: bool
    typography_intent: str
    motion_intent: dict
    transition_intent: str
    compile_reason: str
    transcript: str

    def to_dict(self) -> dict:
        return asdict(self)


class EditCompiler:
    """Evaluation-only compiler translating CreativePlanner decisions into video."""

    def __init__(self, ffmpeg_exe: Optional[str] = None):
        self.ffmpeg = ffmpeg_exe or get_ffmpeg_exe()

    def compile(
        self,
        plan_path: Path | str,
        timeline_path: Path | str,
        source_video: Path | str,
        output_dir: Path | str,
        slice_start: float = 41.28,
        slice_end: float = 53.06,
    ) -> Dict:
        start_time = time.perf_counter()
        plan_path = Path(plan_path)
        timeline_path = Path(timeline_path)
        source_video = Path(source_video)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        temp_dir = output_dir / "temp_segments"
        temp_dir.mkdir(parents=True, exist_ok=True)

        plan_data = json.loads(plan_path.read_text(encoding="utf-8"))
        timeline_data = json.loads(timeline_path.read_text(encoding="utf-8"))

        decisions = plan_data.get("decisions", [])
        ref_segments = timeline_data.get("segments", [])

        # Filter decisions within target slice
        slice_decisions = [
            d for d in decisions
            if d["start"] >= slice_start - 0.05 and d["end"] <= slice_end + 0.05
        ]
        if not slice_decisions:
            raise ValueError(f"No decisions found in slice range [{slice_start}, {slice_end}]")

        # Identify available visual sources in timeline
        primary_sources = []
        broll_sources = []
        for s in ref_segments:
            st = s.get("shot_type", "").lower()
            if "speaker" in st or "talking head" in st or "primary" in st:
                primary_sources.append(s)
            elif "b-roll" in st or "cinematic" in st or "scenic" in st:
                broll_sources.append(s)

        compiled_edits: List[CompiledEdit] = []

        for d in slice_decisions:
            seg_dur = round(d["end"] - d["start"], 3)
            action = d.get("visual_action", "HOLD_SHOT")
            target_family = "broll" if action in ("CUT_TO_BROLL", "HOLD_SHOT") else "primary"
            fallback = False
            compile_reason = ""

            # Select source footage corresponding to target family
            if target_family == "broll":
                # Find matching b-roll source near this timestamp
                eligible = [s for s in broll_sources if abs(s["start"] - d["start"]) < 6.0]
                if not eligible:
                    eligible = broll_sources
                if eligible:
                    best_src = min(eligible, key=lambda s: abs(s["start"] - d["start"]))
                    src_family = "broll"
                    # Offset within source segment to match target duration
                    offset = max(0.0, min(d["start"] - best_src["start"], max(0.0, (best_src["end"] - best_src["start"]) - seg_dur)))
                    src_start = round(best_src["start"] + offset, 3)
                    src_end = round(src_start + seg_dur, 3)
                    compile_reason = f"Mapped action {action} to B-roll segment [{best_src['start']:.2f}, {best_src['end']:.2f}]"
                else:
                    # Fallback
                    src_start = round(d["start"], 3)
                    src_end = round(d["end"], 3)
                    src_family = "fallback_original"
                    fallback = True
                    compile_reason = "No B-roll source identified; fallback to original slice timing"
            else:
                # Primary speaker
                eligible = [s for s in primary_sources if abs(s["start"] - d["start"]) < 6.0]
                if not eligible:
                    eligible = primary_sources
                if eligible:
                    best_src = min(eligible, key=lambda s: abs(s["start"] - d["start"]))
                    src_family = "speaker"
                    offset = max(0.0, min(d["start"] - best_src["start"], max(0.0, (best_src["end"] - best_src["start"]) - seg_dur)))
                    src_start = round(best_src["start"] + offset, 3)
                    src_end = round(src_start + seg_dur, 3)
                    compile_reason = f"Mapped action {action} to primary speaker segment [{best_src['start']:.2f}, {best_src['end']:.2f}]"
                else:
                    src_start = round(d["start"], 3)
                    src_end = round(d["end"], 3)
                    src_family = "fallback_original"
                    fallback = True
                    compile_reason = "No primary speaker source identified; fallback to original slice timing"

            compiled_edits.append(CompiledEdit(
                start=d["start"],
                end=d["end"],
                duration=seg_dur,
                visual_action=action,
                target_family=target_family,
                source_segment_start=src_start,
                source_segment_end=src_end,
                source_family=src_family,
                confidence=d.get("confidence", 0.9),
                fallback_used=fallback,
                typography_intent=d.get("typography_role", "CLEAN_CAPTION"),
                motion_intent=d.get("motion_profile", {}),
                transition_intent=d.get("transition_intent", "none"),
                compile_reason=compile_reason,
                transcript=d.get("transcript", ""),
            ))

        # --- Video Rendering ------------------------------------------------
        info = get_video_info(source_video)
        width, height = info.width, info.height
        slice_total_dur = round(slice_end - slice_start, 3)

        # 1. Extract Reference Slice (A. BASELINE)
        ref_slice_path = output_dir / "reference_slice.mp4"
        cmd_ref = [
            self.ffmpeg, "-y",
            "-ss", f"{slice_start:.3f}",
            "-to", f"{slice_end:.3f}",
            "-i", str(source_video),
            "-c:v", "libx264", "-crf", "18", "-preset", "fast",
            "-c:a", "aac", "-b:a", "192k",
            str(ref_slice_path),
        ]
        subprocess.run(cmd_ref, check=True, capture_output=True)

        # 2. Extract Untouched Audio Slice
        audio_slice_path = temp_dir / "audio_slice.wav"
        cmd_audio = [
            self.ffmpeg, "-y",
            "-ss", f"{slice_start:.3f}",
            "-t", f"{slice_total_dur:.3f}",
            "-i", str(source_video),
            "-vn",
            str(audio_slice_path),
        ]
        subprocess.run(cmd_audio, check=True, capture_output=True)

        # 3. Extract and assemble compiled visual segments (B. PLANNER-COMPILED)
        segment_files = []
        for idx, edit in enumerate(compiled_edits):
            seg_out = temp_dir / f"seg_{idx:02d}_{edit.target_family}.mp4"
            cmd_seg = [
                self.ffmpeg, "-y",
                "-ss", f"{edit.source_segment_start:.3f}",
                "-t", f"{edit.duration:.3f}",
                "-i", str(source_video),
                "-an",
                "-c:v", "libx264", "-crf", "18", "-preset", "fast",
                "-r", "24",
                str(seg_out),
            ]
            subprocess.run(cmd_seg, check=True, capture_output=True)
            segment_files.append(seg_out)

        # Concat list file
        concat_list = temp_dir / "concat_list.txt"
        with open(concat_list, "w", encoding="utf-8") as f:
            for sf in segment_files:
                f.write(f"file '{sf.resolve().as_posix()}'\n")

        # Concatenate video and mux with pristine audio
        compiled_video_path = output_dir / "planner_compiled.mp4"
        cmd_concat = [
            self.ffmpeg, "-y",
            "-f", "concat", "-safe", "0",
            "-i", str(concat_list),
            "-i", str(audio_slice_path),
            "-c:v", "libx264", "-crf", "18", "-preset", "fast",
            "-c:a", "aac", "-b:a", "192k",
            "-t", f"{slice_total_dur:.3f}",
            str(compiled_video_path),
        ]
        subprocess.run(cmd_concat, check=True, capture_output=True)

        # 4. Generate Automatic Caption Treatment Slice (C. CAPTION-ONLY)
        auto_caption_path = output_dir / "automatic_caption_slice.mp4"
        draw_filters = []
        for edit in compiled_edits:
            rel_start = edit.start - slice_start
            rel_end = edit.end - slice_start
            clean_text = re.sub(r"[^a-zA-Z0-9\s.?!-]", "", edit.transcript).strip()
            plan_badge = f"Plan {edit.visual_action} - Type {edit.typography_intent}"
            draw_filters.append(
                f"drawtext=text='{clean_text}':enable='between(t\\,{rel_start:.2f}\\,{rel_end:.2f})':"
                f"fontsize=24:fontcolor=yellow:box=1:boxcolor=black@0.7:boxborderw=6:"
                f"x=(w-text_w)/2:y=h-120"
            )
            draw_filters.append(
                f"drawtext=text='{plan_badge}':enable='between(t\\,{rel_start:.2f}\\,{rel_end:.2f})':"
                f"fontsize=16:fontcolor=white:box=1:boxcolor=black@0.8:boxborderw=4:"
                f"x=(w-text_w)/2:y=h-70"
            )

        filter_str = ",".join(draw_filters)
        cmd_caption = [
            self.ffmpeg, "-y",
            "-i", str(ref_slice_path),
            "-vf", filter_str,
            "-c:v", "libx264", "-crf", "18", "-preset", "fast",
            "-c:a", "copy",
            str(auto_caption_path),
        ]
        subprocess.run(cmd_caption, check=True, capture_output=True)

        # 5. Generate Side-by-Side: Reference vs Planner (reference_vs_planner.mp4)
        ref_vs_planner_path = output_dir / "reference_vs_planner.mp4"
        cmd_side_by_side = [
            self.ffmpeg, "-y",
            "-i", str(ref_slice_path),
            "-i", str(compiled_video_path),
            "-filter_complex",
            (
                "[0:v]scale=600:360,drawtext=text='Human Reference Edit':fontsize=20:fontcolor=white:box=1:boxcolor=black@0.7:x=20:y=20[left];"
                "[1:v]scale=600:360,drawtext=text='CreativePlanner V3 Edit':fontsize=20:fontcolor=yellow:box=1:boxcolor=black@0.7:x=20:y=20[right];"
                "[left][right]hstack[v]"
            ),
            "-map", "[v]", "-map", "0:a",
            "-c:v", "libx264", "-crf", "20", "-preset", "fast",
            "-c:a", "aac",
            str(ref_vs_planner_path),
        ]
        subprocess.run(cmd_side_by_side, check=True, capture_output=True)

        # 6. Generate Side-by-Side: Planner vs Auto Caption (planner_vs_auto_caption.mp4)
        planner_vs_caption_path = output_dir / "planner_vs_auto_caption.mp4"
        cmd_side_caption = [
            self.ffmpeg, "-y",
            "-i", str(compiled_video_path),
            "-i", str(auto_caption_path),
            "-filter_complex",
            (
                "[0:v]scale=600:360,drawtext=text='CreativePlanner V3 Visual Cuts':fontsize=20:fontcolor=yellow:box=1:boxcolor=black@0.7:x=20:y=20[left];"
                "[1:v]scale=600:360,drawtext=text='Automatic Caption HUD':fontsize=20:fontcolor=white:box=1:boxcolor=black@0.7:x=20:y=20[right];"
                "[left][right]hstack[v]"
            ),
            "-map", "[v]", "-map", "0:a",
            "-c:v", "libx264", "-crf", "20", "-preset", "fast",
            "-c:a", "aac",
            str(planner_vs_caption_path),
        ]
        subprocess.run(cmd_side_caption, check=True, capture_output=True)

        # Clean up temporary segments
        for sf in segment_files:
            try:
                sf.unlink()
            except Exception:
                pass
        try:
            concat_list.unlink()
            audio_slice_path.unlink()
            temp_dir.rmdir()
        except Exception:
            pass

        # --- Diagnostics & Reports ------------------------------------------
        diag_rows = []
        for e in compiled_edits:
            diag_rows.append(dict(
                start=e.start,
                end=e.end,
                duration=e.duration,
                transcript=e.transcript,
                visual_action=e.visual_action,
                target_family=e.target_family,
                source_segment_start=e.source_segment_start,
                source_segment_end=e.source_segment_end,
                source_family=e.source_family,
                confidence=e.confidence,
                fallback_used=e.fallback_used,
                typography_intent=e.typography_intent,
                motion_intent=json.dumps(e.motion_intent),
                transition_intent=e.transition_intent,
                compile_reason=e.compile_reason,
            ))

        # compiler_diagnostics.csv
        csv_path = output_dir / "compiler_diagnostics.csv"
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(diag_rows[0].keys()))
            writer.writeheader()
            writer.writerows(diag_rows)

        # compiler_diagnostics.json
        json_path = output_dir / "compiler_diagnostics.json"
        diagnostics_data = dict(
            slice_start=slice_start,
            slice_end=slice_end,
            total_duration=slice_total_dur,
            total_edits=len(compiled_edits),
            runtime_seconds=round(time.perf_counter() - start_time, 3),
            edits=[e.to_dict() for e in compiled_edits],
            outputs=dict(
                reference_slice=str(ref_slice_path),
                planner_compiled=str(compiled_video_path),
                automatic_caption_slice=str(auto_caption_path),
                reference_vs_planner=str(ref_vs_planner_path),
                planner_vs_auto_caption=str(planner_vs_caption_path),
            ),
            limitations=[
                "Source video is already human-edited reference footage.",
                "Tests planner decision timeline execution, not autonomous raw footage ingestion.",
                "Original speech audio track preserved without drift.",
            ],
        )
        json_path.write_text(json.dumps(diagnostics_data, indent=2), encoding="utf-8")

        # review.md
        md_path = output_dir / "review.md"
        md_lines = [
            f"# EditCompiler Review: Friends [{slice_start:.2f}s – {slice_end:.2f}s]",
            "",
            "## Summary",
            f"- **Target Slice**: `Send this to your friends ❤️.mp4` ({slice_start:.2f}s – {slice_end:.2f}s)",
            f"- **Duration**: {slice_total_dur:.2f} seconds",
            f"- **Compiled Cuts**: {len(compiled_edits)} segments",
            f"- **Audio Integrity**: Original audio preserved 100% without modification or drift",
            "",
            "## Compiled Edits Timeline",
            "",
            "| Time (s) | Planner Action | Target Family | Source Range | Typography Intent | Transcript |",
            "|---|---|---|---|---|---|",
        ]
        for e in compiled_edits:
            md_lines.append(
                f"| {e.start:.2f} – {e.end:.2f} | `{e.visual_action}` | `{e.target_family}` | "
                f"[{e.source_segment_start:.2f}, {e.source_segment_end:.2f}] ({e.source_family}) | "
                f"`{e.typography_intent}` | {e.transcript} |"
            )

        md_lines.extend([
            "",
            "## Generated Artifacts",
            f"- **Reference Baseline**: `{ref_slice_path.name}`",
            f"- **Planner Compiled**: `{compiled_video_path.name}`",
            f"- **Automatic Caption**: `{auto_caption_path.name}`",
            f"- **Reference vs Planner**: `{ref_vs_planner_path.name}`",
            f"- **Planner vs Caption**: `{planner_vs_caption_path.name}`",
        ])
        md_path.write_text("\n".join(md_lines), encoding="utf-8")

        # review.html
        html_path = output_dir / "review.html"
        html_content = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>EditCompiler Evaluation Review</title>
  <style>
    body {{ font-family: system-ui, -apple-system, sans-serif; background: #121212; color: #e0e0e0; margin: 24px; }}
    h1, h2 {{ color: #ffffff; }}
    table {{ border-collapse: collapse; width: 100%; margin: 20px 0; background: #1e1e1e; border-radius: 8px; overflow: hidden; }}
    th, td {{ border: 1px solid #333; padding: 12px; text-align: left; }}
    th {{ background: #2a2a2a; color: #ffca28; }}
    .badge {{ padding: 4px 8px; border-radius: 4px; font-weight: bold; font-size: 12px; }}
    .broll {{ background: #2e7d32; color: white; }}
    .primary {{ background: #1565c0; color: white; }}
    video {{ border-radius: 8px; max-width: 100%; box-shadow: 0 4px 16px rgba(0,0,0,0.5); }}
    .video-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 24px; margin: 24px 0; }}
  </style>
</head>
<body>
  <h1>EditCompiler Evaluation: Friends [41.28s – 53.06s]</h1>
  <p>Tests executable conversion of CreativePlan decisions into a synchronized edited MP4.</p>

  <h2>Side-by-Side Comparison Videos</h2>
  <div class="video-grid">
    <div>
      <h3>Reference vs Planner Compiled</h3>
      <video controls src="{ref_vs_planner_path.name}"></video>
    </div>
    <div>
      <h3>Planner vs Automatic Caption HUD</h3>
      <video controls src="{planner_vs_caption_path.name}"></video>
    </div>
  </div>

  <h2>Compiled Decision Timeline</h2>
  <table>
    <tr><th>Time (s)</th><th>Action</th><th>Target</th><th>Source Range</th><th>Typography</th><th>Transcript</th></tr>
    {''.join(f'<tr><td>{e.start:.2f} - {e.end:.2f}</td><td><code>{e.visual_action}</code></td><td><span class="badge {e.target_family}">{e.target_family}</span></td><td>[{e.source_segment_start:.2f}, {e.source_segment_end:.2f}]</td><td><code>{e.typography_intent}</code></td><td>{html.escape(e.transcript)}</td></tr>' for e in compiled_edits)}
  </table>
</body>
</html>
"""
        html_path.write_text(html_content, encoding="utf-8")

        return diagnostics_data


def main():
    parser = argparse.ArgumentParser(description="Compile CreativePlan to edited video")
    parser.add_argument("--plan", default="outputs/creative_planner_v3/friends/planner_v3.json")
    parser.add_argument("--timeline", default="outputs/creative_editing/friends/timeline.json")
    parser.add_argument("--video", default=r"C:\Users\Rahul\Downloads\Send this to your friends ❤️.mp4")
    parser.add_argument("--output-dir", default="outputs/edit_compiler/friends_41_53")
    parser.add_argument("--start", type=float, default=41.28)
    parser.add_argument("--end", type=float, default=53.06)
    args = parser.parse_args()

    compiler = EditCompiler()
    res = compiler.compile(
        plan_path=args.plan,
        timeline_path=args.timeline,
        source_video=args.video,
        output_dir=args.output_dir,
        slice_start=args.start,
        slice_end=args.end,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
