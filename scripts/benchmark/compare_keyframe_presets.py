"""Compare keyframe motion presets against a saved CreativePlan on real footage.

Re-animates the plan's approved geometry (rest slots and word onsets come from
``approved_states``) with each preset, renders every variant through the
production ``compose`` with the plan's execution style, and writes a
side-by-side video, a frame sheet and a JSON report under
``benchmarks/generated/keyframe-motion/`` (ignored).

Checks per variant: frame-exact sampling clock, speech onsets, motion
smoothness, rendered containment, replay determinism and rendering cost. It
also re-exports the approved states quantized to whole frames and verifies the
result is identical to the original export (legacy captions are untouched).

    python -m scripts.benchmark.compare_keyframe_presets \\
        --plan benchmarks/generated/redline-rev8/final/asus_12s.creative-plan.json \\
        --source benchmarks/generated/redline-rev8/inputs/asus_12s.mp4 --label asus_portrait
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from copy import deepcopy
from fractions import Fraction
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
sys.path.insert(0, str(ROOT))

from magic_hour_subtitles._0_media.ffmpeg import get_ffmpeg_exe, get_video_info  # noqa: E402
from magic_hour_subtitles._0_media.identity import media_sha256  # noqa: E402
from magic_hour_subtitles._3_creative.creative_plan_io import load_creative_plan  # noqa: E402
from magic_hour_subtitles._3_creative.motion.keyframe_motion import KeyframeMotionPlan, resolve_motion_preset  # noqa: E402
from magic_hour_subtitles._4_layout.keyframe_sampling import (  # noqa: E402
    animated_caption_from_states,
    build_frame_timeline,
    export_frame_owners,
)
from magic_hour_subtitles._5_render.compositor import compose, overlay_frame_clock  # noqa: E402
from magic_hour_subtitles._5_render.renderer import SubtitleRenderer  # noqa: E402
from magic_hour_subtitles.core.models import SubtitleState  # noqa: E402

OUTPUT = ROOT / "benchmarks/generated/keyframe-motion"
PRESETS = ("kinetic_punch", "soft_editorial", "line_rise_typewriter")
LABEL_FONT = "assets/fonts/Anton/Anton-Regular.ttf"
READABLE_OPACITY = 0.5


def group_by_caption(states, captions):
    starts = [c.start for c in captions]
    groups = [[] for _ in captions]
    for state in states:
        index = max((i for i, s in enumerate(starts) if s - 1e-3 <= state.start), default=0)
        groups[index].append(state)
    return groups


def animated_captions(plan, states):
    style = plan.execution_style
    result = []
    for index, (caption, group) in enumerate(zip(plan.captions, group_by_caption(states, plan.captions))):
        if not group:
            continue
        final_words = sorted(group, key=lambda s: s.start)[-1].rendered_words
        primary = caption.primary_span if len(final_words) == len(caption.words) else ()
        result.append(animated_caption_from_states(group, font_size=style.font_size,
                                                   primary_span=primary, label=f"caption[{index}]"))
    return result


def frame_words(states, owners):
    """Per frame: {(text, x, y): word} for the displayed state (presets keep x)."""
    return [{} if o is None else {(w.text, w.x, w.y): w for w in states[o].rendered_words} for o in owners]


def onsets(frames, readable):
    first = {}
    for k, words in enumerate(frames):
        for key, word in words.items():
            if key not in first and (not readable or word.opacity >= READABLE_OPACITY):
                first[key] = k
    return first


def smoothness(frames, rate):
    """Per word entrance: frames in motion and the largest single-frame jump share."""
    tracks = {}
    for k, words in enumerate(frames):
        for key, w in words.items():
            tracks.setdefault(key, []).append((k, w.opacity, w.scale, w.x, w.y_offset,
                                               w.visible_characters or len(w.text)))
    moving, jumps, longest_hold = [], 0, 0
    for samples in tracks.values():
        values = [s[1:] for s in samples]
        changes = [i for i in range(1, len(values)) if values[i] != values[i - 1]]
        if not changes:
            continue
        span = changes[-1] + 1
        moving.append(span)
        for channel in range(5):
            series = [v[channel] for v in values[: span + 1]]
            total = max(series) - min(series)
            if total <= 0 or span < 3:
                continue
            step = max(abs(series[i] - series[i - 1]) for i in range(1, len(series)))
            if step > 0.6 * total:
                jumps += 1
                break
    return {
        "animated_words": len(moving),
        "median_motion_frames": statistics.median(moving) if moving else 0,
        "median_motion_ms": round(1000 * statistics.median(moving) / float(rate), 1) if moving else 0,
        "abrupt_animations": jumps,
    }


def framemd5(path: Path) -> list[str]:
    out = subprocess.run([get_ffmpeg_exe(), "-v", "error", "-i", str(path), "-map", "0:v:0",
                          "-f", "framemd5", "-"], capture_output=True, text=True, check=True).stdout
    return [line.rsplit(",", 1)[-1].strip() for line in out.splitlines() if line and not line.startswith("#")]


def render_variant(plan, source, video, states, out: Path) -> float:
    began = time.perf_counter()
    compose(source_video=source, output_path=out, states=states, video_info=video,
            style=deepcopy(plan.execution_style), **deepcopy(plan.execution_compositor))
    return round(time.perf_counter() - began, 2)


def containment(plan, video, captions, motion, rate, approved_groups):
    """Rendered ink must stay inside the envelope reservation and the frame.

    Each caption is sampled on its own so every state is checked against its
    own caption. Also reports how far motion extends beyond the footprint
    placement approved for the caption (the union of its approved renders).
    """
    renderer = SubtitleRenderer(video, plan.execution_style)

    def box(state):
        return renderer.render(state).getchannel("A").getbbox()

    report = {"violations": [], "max_overflow_beyond_approved_px": 0, "outside_frame": 0}
    for caption, approved in zip(captions, approved_groups):
        rest = box(SubtitleState(rendered_words=list(caption.words), start=0, end=1,
                                 caption_style=caption.caption_style, visual_style=caption.visual_style))
        boxes = [b for b in (box(s) for s in approved) if b]
        footprint = (min(b[0] for b in boxes), min(b[1] for b in boxes),
                     max(b[2] for b in boxes), max(b[3] for b in boxes))
        states, diagnostics = build_frame_timeline(rate=rate, animated=[(caption, motion)])
        reserve = diagnostics["envelopes"][caption.label].reserve(rest)
        for state in states:
            ink = box(state)
            if ink is None:
                continue
            if not (reserve[0] <= ink[0] and reserve[1] <= ink[1] and ink[2] <= reserve[2] and ink[3] <= reserve[3]):
                report["violations"].append({"caption": caption.label, "ink": ink, "reserve": reserve})
            if ink[0] < 0 or ink[1] < 0 or ink[2] > video.width or ink[3] > video.height:
                report["outside_frame"] += 1
            overflow = max(footprint[0] - ink[0], footprint[1] - ink[1], ink[2] - footprint[2], ink[3] - footprint[3], 0)
            report["max_overflow_beyond_approved_px"] = max(report["max_overflow_beyond_approved_px"], overflow)
    report["violations"] = report["violations"][:5]
    return report


def side_by_side(paths: dict[str, Path], out: Path, portrait: bool) -> None:
    names = list(paths)
    inputs = [arg for name in names for arg in ("-i", str(paths[name]))]
    tile_w, tile_h = (360, 640) if portrait else (943, 530)
    chains = []
    for i, name in enumerate(names):
        chains.append(f"[{i}:v]scale={tile_w}:{tile_h},drawtext=fontfile='{LABEL_FONT}':text='{name}':"
                      f"x=12:y=12:fontsize={28 if portrait else 34}:fontcolor=yellow:box=1:boxcolor=black@0.6[v{i}]")
    if portrait:
        layout = "|".join(f"{i * tile_w}_0" for i in range(len(names)))
    else:
        layout = "|".join(f"{(i % 2) * tile_w}_{(i // 2) * tile_h}" for i in range(len(names)))
    graph = ";".join(chains) + ";" + "".join(f"[v{i}]" for i in range(len(names))) + \
        f"xstack=inputs={len(names)}:layout={layout}[out]"
    subprocess.run([get_ffmpeg_exe(), "-v", "error", "-y", *inputs, "-filter_complex", graph,
                    "-map", "[out]", "-map", "0:a?", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", str(out)], check=True, cwd=ROOT)


def frame_sheet(video: Path, out: Path, times: list[float]) -> None:
    from PIL import Image
    tiles = []
    for t in times:
        frame = out.with_suffix(f".{t:.2f}.png")
        subprocess.run([get_ffmpeg_exe(), "-v", "error", "-y", "-ss", f"{t}", "-i", str(video),
                        "-frames:v", "1", str(frame)], check=True)
        tiles.append(Image.open(frame).convert("RGB"))
        frame.unlink()
    width = max(t.width for t in tiles)
    sheet = Image.new("RGB", (width, sum(t.height for t in tiles)))
    y = 0
    for tile in tiles:
        sheet.paste(tile, (0, y))
        y += tile.height
    sheet.save(out)


def run(args) -> dict:
    plan = load_creative_plan(args.plan)
    source = Path(args.source)
    if media_sha256(source) != plan.source_sha256:
        raise SystemExit(f"{source}: content differs from the plan's source")
    video = get_video_info(source)
    if video != plan.execution_video_info:
        raise SystemExit("Source metadata differs from the plan's execution video")
    folder = args.output / args.label
    folder.mkdir(parents=True, exist_ok=True)
    approved = list(plan.approved_states)
    rate = overlay_frame_clock(video, plan.execution_style)
    captions = animated_captions(plan, approved)
    approved_groups = group_by_caption(approved, plan.captions)
    approved_groups = [g for g in approved_groups if g]

    report = {"plan": str(args.plan), "source": str(source), "video": vars(video), "composite_fps": str(rate),
              "captions": len(captions), "approved_states": len(approved), "variants": {}}

    timeline, owners = export_frame_owners(approved, rate, video.duration)
    base_frames = frame_words(timeline, owners)
    base_onsets, base_readable = onsets(base_frames, False), onsets(base_frames, True)

    renders: dict[str, Path] = {}
    baseline = folder / "baseline.mp4"
    report["variants"]["baseline"] = {
        "states": len(approved),
        "states_never_displayed": len(timeline) - len({o for o in owners if o is not None}),
        "compose_s": render_variant(plan, source, video, approved, baseline),
        "smoothness": smoothness(base_frames, rate),
    }
    renders["baseline (rev8)"] = baseline

    quantized, _ = build_frame_timeline(rate=rate, legacy_states=approved, video_duration=video.duration)
    quantized_out = folder / "baseline_quantized.mp4"
    render_variant(plan, source, video, quantized, quantized_out)
    report["legacy_quantized_identical"] = framemd5(baseline) == framemd5(quantized_out)
    quantized_out.unlink()

    for preset in args.presets:
        motion = resolve_motion_preset(preset)
        began = time.perf_counter()
        states, diagnostics = build_frame_timeline(rate=rate, animated=[(c, motion) for c in captions],
                                                   video_duration=video.duration)
        sample_ms = round(1000 * (time.perf_counter() - began), 1)
        restored = KeyframeMotionPlan.from_dict(json.loads(motion.canonical_json()))
        replayed, _ = build_frame_timeline(rate=rate, animated=[(c, restored) for c in captions],
                                           video_duration=video.duration)
        new_timeline, new_owners = export_frame_owners(states, rate, video.duration)
        frames = frame_words(new_timeline, new_owners)
        new_onsets, new_readable = onsets(frames, False), onsets(frames, True)
        onset_delta = [new_onsets[k] - base_onsets[k] for k in base_onsets if k in new_onsets]
        readable_delta = [new_readable[k] - base_readable[k] for k in base_readable if k in new_readable]
        out = folder / f"{preset}.mp4"
        entry = {
            "states": len(states),
            "sample_ms": sample_ms,
            "compose_s": render_variant(plan, source, video, states, out),
            "frame_aligned": all(abs(s.start * rate - round(s.start * rate)) < 1e-6 for s in states),
            "states_never_displayed": len(states) - len({o for o in new_owners if o is not None}),
            "replay_states_identical": replayed == states,
            "onset_delta_frames": {"min": min(onset_delta), "max": max(onset_delta)},
            "readable_onset_delta_frames": {"min": min(readable_delta), "max": max(readable_delta),
                                            "late_words": sum(d > 0 for d in readable_delta)},
            "words_compared": len(onset_delta),
            "overlaps": diagnostics["overlaps"],
            "envelope": {"max_scale_ratio": diagnostics["max_scale_ratio"],
                         "max_abs_dx_px": diagnostics["max_abs_dx_px"],
                         "max_abs_dy_px": diagnostics["max_abs_dy_px"]},
            "smoothness": smoothness(frames, rate),
            "containment": containment(plan, video, captions, motion, rate, approved_groups),
        }
        if preset == args.presets[0]:
            repeat = folder / f"{preset}.repeat.mp4"
            render_variant(plan, source, video, states, repeat)
            entry["render_repeat_identical"] = framemd5(out) == framemd5(repeat)
            repeat.unlink()
        report["variants"][preset] = entry
        renders[preset] = out

    portrait = video.height > video.width
    comparison = folder / "side_by_side.mp4"
    side_by_side(renders, comparison, portrait)
    starts = [c.start for c in captions]
    frame_sheet(comparison, folder / "sheet.png", [round(s + d, 2) for s in starts[1:4] for d in (0.03, 0.12)])
    report["side_by_side"] = str(comparison.relative_to(ROOT))
    (folder / "report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--presets", nargs="+", default=list(PRESETS))
    report = run(parser.parse_args())
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
