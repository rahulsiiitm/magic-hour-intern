"""Controlled subtitle candidate evaluation; never changes production defaults.

Run as ``python -m scripts.benchmark.evaluate_caption_candidates --manifest ...``.
The manifest supplies local benchmark excerpts and existing typography presets.
One production planning pass supplies immutable aligned words and caption groups.
"""
from __future__ import annotations

from datetime import date

import argparse
from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import platform
import subprocess
from unittest.mock import patch

from PIL import Image

from magic_hour_subtitles._3_creative.planning.caption_analysis import V3_HERO_REJECT, normalize_word
from magic_hour_subtitles._4_layout.caption_composition import CaptionComposition as Composition
from magic_hour_subtitles._4_layout.caption_composition import CaptionCompositionPolicy
from magic_hour_subtitles._3_creative.style.caption_style_presets import apply_caption_style_preset, resolve_caption_style_preset
from magic_hour_subtitles._5_render.compositor import compose, normalise_timeline
from magic_hour_subtitles._0_media.ffmpeg import get_ffmpeg_exe, get_video_info, run_ffmpeg
from magic_hour_subtitles._4_layout.layout import LayoutEngine
from magic_hour_subtitles.core.models import LayoutConfig, PipelineConfig, StyleConfig, Word
from magic_hour_subtitles.pipeline import run_pipeline
from magic_hour_subtitles._5_render.renderer import SubtitleRenderer
from scripts.benchmark.utils import write_json, staged_media_path, commit_staged_media
from scripts.benchmark.evaluate_benchmarks import create_comparison_video
from scripts.benchmark.evaluate_caption_style_presets import create_study_sheet
from magic_hour_subtitles.core.contracts import CaptionStyleMode


CANDIDATES = {
    "A_baseline": dict(composition="inline", typography="veed_script", micro_timing=False),
    "B_composition": dict(composition="eligible-balanced", typography="veed_script", micro_timing=False),
    "C_typography": dict(composition="eligible-balanced", typography="category-preset", micro_timing=False),
    "D_full": dict(composition="eligible-balanced", typography="category-preset", micro_timing=True),
    "MVP_inline": dict(composition="inline", typography="category-preset", micro_timing=True),
}


def fingerprint(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def eligible_policy(plan, requested):
    """Eligibility only; all line decisions/fallbacks remain in LayoutEngine."""
    count = len(plan.caption.words)
    if requested in ("eligible-balanced", Composition.TWO_LINE_BALANCED.value):
        return Composition.TWO_LINE_BALANCED if count >= 4 else Composition.INLINE
    policy = Composition(requested)
    if policy in (Composition.HERO_CENTERED, Composition.HERO_SECOND_LINE):
        if not 3 <= count <= 6 or plan.dynamic_hero_index is None:
            return Composition.INLINE
    return policy


def build_candidate(plans, video, base_style, layout, preset, candidate):
    spec = CANDIDATES[candidate] if isinstance(candidate, str) else candidate
    style = base_style
    if spec["typography"] == "category-preset":
        style = apply_caption_style_preset(style, resolve_caption_style_preset(preset))
    style = replace(style, enable_animation=spec["micro_timing"],
                    perceptual_word_offset_ms=30 if spec["micro_timing"] else 0,
                    opening_fade_duration_ms=0)
    policies = [eligible_policy(p, spec["composition"]) for p in plans]
    engines, timelines = {}, {}
    for policy in set(policies):
        engine = LayoutEngine(video, style, layout, CaptionCompositionPolicy(composition=policy))
        timelines[policy] = engine.build_dynamic_states(plans)
        engines[policy] = engine
    # Build each policy with the full next-caption context, then select states.
    # This preserves production's crowded-word bounds and final-caption hold.
    indices = {p.caption.words[0].start: i for i, p in enumerate(plans)}
    states = []
    for policy, timeline in timelines.items():
        for state in timeline:
            index = indices[state.rendered_words[0].raw_start]
            if policies[index] == policy:
                states.append(state)
    states.sort(key=lambda state: state.start)
    rows = []
    for index, plan in enumerate(plans):
        engine = engines[policies[index]]
        diagnostic = engine.get_composition_diagnostics(plan).to_dict()
        rows.append(dict(index=index, text=plan.caption.text, start=plan.caption.start,
                         end=plan.caption.end, word_count=len(plan.caption.words),
                         selected_policy=policies[index].value,
                         hero_score=plan.hero_score, hero_reason=plan.hero_reason,
                         **diagnostic))
    return style, normalise_timeline(states, video.duration), rows


def timing_audit(words, states, duration, fps):
    """Measure actual state visibility, keyed by time AND text (including repeats).

    Holding already spoken text is intentional. Holding is_current beyond its
    acoustic end is reported separately, not mislabeled as early future text.
    Frame quantization is a bound, not a claim of perceptual synchronization.
    """
    first, active_early, active_late = {}, [], []
    for state in states:
        for word in state.rendered_words:
            key = (word.raw_start, word.raw_end, word.text)
            if word.opacity > 0:
                first.setdefault(key, state.start)
            if word.is_current:
                if state.start < word.aligned_start - 1e-6:
                    active_early.append(dict(word=word.text, time=state.start, onset=word.aligned_start))
                if state.end > word.aligned_end + 1e-6:
                    active_late.append(dict(word=word.text, start=state.start,
                                           held_until=state.end, speech_end=word.aligned_end))
    rows = []
    for index, word in enumerate(words):
        # Display capitalization can differ; timing uniquely identifies source words.
        matches = [t for (start, end, _), t in first.items()
                   if abs(start-word.start) < 1e-7 and abs(end-word.end) < 1e-7]
        onset = word.aligned_start if word.aligned_start is not None else word.start
        end = word.aligned_end if word.aligned_end is not None else word.end
        visible = min(matches) if matches else None
        rows.append(dict(index=index, word=word.text, onset=onset, end=end,
                         alignment_score=word.alignment_score, alignment_source=word.alignment_source,
                         first_visible=visible,
                         delay_ms=None if visible is None else round((visible-onset)*1000, 3),
                         shorter_than_frame=end-onset < 1/fps))
    return dict(words=rows,
                missing_words=[r for r in rows if r["first_visible"] is None],
                early_words=[r for r in rows if r["delay_ms"] is not None and r["delay_ms"] < -0.001],
                active_before_onset=active_early, active_after_acoustic_end=active_late,
                nonpositive_states=sum(s.end <= s.start for s in states),
                overlapping_states=sum(a.end > b.start+1e-7 for a, b in zip(states, states[1:])),
                final_hold_seconds=max(0, duration-rows[-1]["end"]) if rows else 0,
                frame_quantization_bound_ms=1000/fps)


def raster_audit(states, video, style, layout):
    renderer = SubtitleRenderer(video, style)
    outside_frame, outside_safe = [], []
    for index, state in enumerate(states):
        bbox = renderer.render(state).getbbox()
        if bbox is None:
            continue
        x0, y0, x1, y1 = bbox
        if x0 == 0 or y0 == 0 or x1 == video.width or y1 == video.height:
            outside_frame.append(index)
        if (x0 < layout.margin_x or x1 > video.width-layout.margin_x
                or y0 < layout.margin_y or y1 > video.height-layout.margin_y):
            outside_safe.append(dict(state=index, bbox=bbox))
    return dict(raster_touches_frame_edge=outside_frame, raster_outside_safe_margins=outside_safe)


def probe_media(path):
    """Decode every packet/frame, retain timestamps and audio extent via PyAV."""
    import av
    with av.open(str(path)) as container:
        video = container.streams.video[0]
        pts = [float(f.time) for f in container.decode(video)]
    with av.open(str(path)) as container:
        audio = list(container.decode(audio=0)) if container.streams.audio else []
    return dict(frame_count=len(pts), first_video_pts=pts[0], last_video_pts=pts[-1],
                monotonic_video_pts=all(a < b for a, b in zip(pts, pts[1:])),
                first_audio_pts=float(audio[0].time) if audio else None,
                audio_end=float(audio[-1].time)+audio[-1].samples/audio[-1].sample_rate if audio else None,
                width=video.width, height=video.height)


def timing_transport_witness(clip, output, states, video, style, words):
    """Verify encoded state timing through the real compositor using visible IDs.

    A small binary marker is added only to this diagnostic copy. Decode marker
    IDs rather than guessing subtitle OCR or mistaking source captions for ours.
    The main comparison videos contain no marker. Skipped animation microstates
    are allowed; early or missing words are not.
    """
    import av
    import numpy as np
    from PIL import ImageDraw

    states = normalise_timeline(states, video.duration)
    index_by_interval = {(s.start, s.end): i+1 for i, s in enumerate(states)}
    if len(states) >= 4096:
        raise ValueError("Timing witness supports fewer than 4096 states")
    original = SubtitleRenderer.render_to_file

    def marked(renderer, state, path):
        original(renderer, state, path)
        code = index_by_interval[(state.start, state.end)]
        bits = [1, 0, 1, 0] + [(code >> bit) & 1 for bit in range(12)]
        with Image.open(path) as source:
            frame = source.convert("RGBA")
        draw = ImageDraw.Draw(frame)
        for index, bit in enumerate(bits):
            draw.rectangle((index*12, 0, index*12+11, 15), fill=(255*bit,)*3+(255,))
        frame.save(path)

    with patch.object(SubtitleRenderer, "render_to_file", marked):
        compose(clip, output, states, video, style)
    decoded_states, invalid = [], []
    first_expected = next(s.start for s in states if s.rendered_words)
    with av.open(str(output)) as container:
        for frame in container.decode(video=0):
            pixels = frame.to_ndarray(format="gray")
            bits = [int(np.mean(pixels[4:12, i*12+3:i*12+9]) > 128) for i in range(16)]
            code = sum(bit << i for i, bit in enumerate(bits[4:]))
            if bits[:4] != [1, 0, 1, 0] or not 1 <= code <= len(states):
                if float(frame.time) >= first_expected+1/max(30, round(video.fps)):
                    invalid.append(float(frame.time))
                continue
            state = states[code-1]
            decoded_states.append(replace(state, start=float(frame.time),
                                          end=float(frame.time)+1/max(30, round(video.fps))))
    audit = timing_audit(words, decoded_states, video.duration, max(30, round(video.fps)))
    audit["invalid_marker_frame_times"] = invalid
    audit["decoded_frames"] = len(decoded_states)
    audit["output_video"] = str(output)
    audit["method"] = "Real compositor and source, diagnostic copy with 12-bit state ID; decoded per-frame word membership, no OCR"
    return audit


def prepare(sample, directory):
    if "benchmark_id" in sample:
        from scripts.benchmark.evaluate_caption_visuals import discover_manifest
        source = discover_manifest(Path("benchmarks/manifests/visual/classification.json"),
                                   selected_ids={sample["benchmark_id"]})[0].input_path
    elif "source_metadata" in sample:
        source = Path(json.loads(Path(sample["source_metadata"]).read_text(encoding="utf-8"))["input_video"])
    else:
        source = Path(sample["video"]).resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Benchmark {sample['id']} missing: {source}")
    identity = dict(source_sha256=fingerprint(source), start=sample["start"], duration=sample["duration"],
                    transcription="small.en/cpu/int8", alignment="wav2vec2-base-960h")
    if sample.get("transcript"):
        identity["transcript_sha256"] = fingerprint(sample["transcript"])
    clip = directory / "source.mp4"
    cache_path = directory / "words.json"
    cached = json.loads(cache_path.read_text()) if cache_path.exists() else None
    if cached is None or cached["identity"] != identity or not clip.exists():
        staged = staged_media_path(clip)
        run_ffmpeg("-y", "-ss", str(sample["start"]), "-i", str(source),
                   "-t", str(sample["duration"]), "-map", "0:v:0", "-map", "0:a?",
                   "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
                   "-c:a", "aac", "-b:a", "192k", str(staged))
        commit_staged_media(staged, clip)
        cached = None
    video = get_video_info(clip)
    config = PipelineConfig(
        input_video=clip, output_video=directory/"planning_only.mp4",
        style=StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC, opening_fade_duration_ms=0),
        layout=LayoutConfig(position="bottom-center-safe", margin_x=round(video.width*.1),
                            margin_y=round(video.height*.05), max_lines=2),
        dynamic_captions=True, layout_position_is_manual=True,
        layout_max_lines_is_manual=True, whisper_model="small.en", whisper_device="cpu",
        whisper_compute_type="int8", transcript_path=sample.get("transcript") if cached is None else None,
        ai_creative=False)
    captured = []
    with ExitStack() as stack:
        stack.enter_context(patch("magic_hour_subtitles.pipeline.compose", return_value=directory/"planning_only.mp4"))
        if cached is not None:
            words = [Word(**row) for row in cached["words"]]
            stack.enter_context(patch("magic_hour_subtitles.pipeline.transcribe", return_value=words))
            stack.enter_context(patch("magic_hour_subtitles.pipeline.align_words", side_effect=lambda _, ws, **kw: ws))
        run_pipeline(config, diagnostics_callback=captured.append)
    diagnostic = captured[0]
    write_json(cache_path, dict(identity=identity, words=[asdict(w) for w in diagnostic.words]))
    if not diagnostic.words:
        raise ValueError(f"No speech detected in {sample['id']}; choose a spoken excerpt")
    return clip, diagnostic, identity


def frame_at(video, timestamp, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_name(f".{path.stem}.staged{path.suffix}")
    staged.unlink(missing_ok=True)
    run_ffmpeg("-y", "-ss", f"{timestamp:.6f}", "-i", str(video), "-frames:v", "1", str(staged))
    if not staged.exists():
        # Container duration can extend past the final VFR picture. FFmpeg can
        # succeed without emitting an image; use the last real picture then.
        import av
        last = None
        with av.open(str(video)) as container:
            for frame in container.decode(video=0):
                last = frame
                if float(frame.time) >= timestamp:
                    break
        if last is None:
            raise ValueError(f"No decoded picture available in {video}")
        last.to_image().save(staged)
    staged.replace(path)
    return path


def composition_study(plans, video, style, layout, clip, directory):
    # One short caption, one longest, and up to two semantic heroes per clip.
    chosen = sorted(set([min(range(len(plans)), key=lambda i: len(plans[i].caption.words)),
                         max(range(len(plans)), key=lambda i: len(plans[i].caption.words))]
                        + [i for i, p in enumerate(plans) if p.dynamic_hero_index is not None
                           and 3 <= len(p.caption.words) <= 6][:2]))
    records, diagnostics = [], []
    for index in chosen:
        plan = plans[index]
        timestamp = min(video.duration-1/30, plan.caption.end + .01)
        source_frame = frame_at(clip, timestamp, directory/f"source_{index}.png")
        for policy in Composition:
            if eligible_policy(plan, policy.value) != policy:
                continue
            engine = LayoutEngine(video, style, layout, CaptionCompositionPolicy(composition=policy))
            states = engine.build_dynamic_states(plans)
            own = [s for s in states if s.rendered_words[0].raw_start == plan.caption.start]
            settled = own[-1]
            with Image.open(source_frame) as source:
                frame = source.convert("RGBA")
            frame.alpha_composite(SubtitleRenderer(video, style).render(settled))
            path = directory/f"{index}_{policy.value}.png"
            frame.convert("RGB").save(path)
            row = dict(index=index, text=plan.caption.text, output_image=str(path),
                       **engine.get_composition_diagnostics(plan).to_dict())
            diagnostics.append(row)
            records.append(dict(output_image=str(path), label=f"{index}: {policy.value}",
                                detail=" | ".join(row["resolved_lines"])))
    board = create_study_sheet(records, directory/"composition.jpg")
    return dict(board=str(board), captions=diagnostics,
                note="Settled states on one shared source frame; timing judged from videos, not this board.")


def evaluate_sample(sample, root, candidates, *, witness=False):
    directory = root/sample["id"]
    directory.mkdir(parents=True, exist_ok=True)
    print(f"Preparing {sample['id']}", flush=True)
    clip, diagnostic, identity = prepare(sample, directory)
    plans = list(diagnostic.caption_plans)
    original = [asdict(p) for p in plans]
    video, layout = diagnostic.video_info, diagnostic.resolved_layout
    report = dict(sample=sample, identity=identity, video=asdict(video),
                  planning="production V3 greedy phrase polish; fixed bottom-center-safe; no classification",
                  caption_plans=original, candidates={})
    previous = directory/"evaluation.json"
    if previous.exists():
        saved = json.loads(previous.read_text(encoding="utf-8"))
        if saved.get("identity") == identity:
            report["candidates"] = saved["candidates"]
            if "composition_study" in saved:
                report["composition_study"] = saved["composition_study"]
    report["source_media"] = probe_media(clip)
    contact = []
    for candidate in candidates:
        print(f"Rendering {sample['id']} / {candidate}", flush=True)
        style, states, rows = build_candidate(plans, video, diagnostic.resolved_style, layout,
                                              sample["preset"], candidate)
        assert original == [asdict(p) for p in plans], "Evaluation mutated shared production plans"
        output = directory/f"{candidate}.mp4"
        compose(clip, output, states, video, style)
        fps = max(30, round(video.fps))
        record = dict(configuration=CANDIDATES[candidate], resolved_style=asdict(style),
                      layout=asdict(layout), captions=rows, output_video=str(output),
                      timing=timing_audit(diagnostic.words, states, video.duration, fps),
                      raster=raster_audit(states, video, style, layout), media=probe_media(output),
                      state_count=len(states), shared_plans_unchanged=True)
        report["candidates"][candidate] = record
        hero_counts = Counter(r["hero_text"] for r in rows if r["hero_text"])
        record["hero_frequency"] = dict(hero_counts)
        record["rejected_vocabulary_heroes"] = [r for r in rows if normalize_word(r["hero_text"]) in V3_HERO_REJECT]
        if witness:
            print(f"Verifying encoded timing {sample['id']} / {candidate}", flush=True)
            record["encoded_timing"] = timing_transport_witness(
                clip, directory/f"{candidate}_timing_witness.mp4", states, video, style, diagnostic.words)
        write_json(directory/f"{candidate}.json", record)
        for index in sorted(set([0, min(2, len(plans)-1), len(plans)-1])):
            own = [s for s in states if s.rendered_words and s.rendered_words[0].raw_start == plans[index].caption.start]
            timestamp = min(video.duration-1/fps, own[-1].start+1/fps)
            path = frame_at(output, timestamp, directory/"frames"/f"{candidate}_{index}.png")
            contact.append(dict(output_image=str(path), label=f"{candidate} / caption {index}",
                                detail=" | ".join(rows[index]["resolved_lines"])))
        write_json(directory/"evaluation.json", report)
    board_name = "candidates.jpg" if len(candidates) > 1 else f"{candidates[0]}.jpg"
    create_study_sheet(contact, directory/board_name, columns=3)
    if "C_typography" in candidates or ("C_typography" in report["candidates"] and "composition_study" not in report):
        style, _, _ = build_candidate(plans, video, diagnostic.resolved_style, layout, sample["preset"], "C_typography")
        report["composition_study"] = composition_study(plans, video, style, layout, clip, directory/"composition")
    comparisons = []
    for left, right in [("A_baseline", "B_composition"), ("B_composition", "C_typography"),
                        ("C_typography", "D_full"), ("D_full", "MVP_inline")]:
        if (directory/f"{left}.mp4").exists() and (directory/f"{right}.mp4").exists():
            output = directory/f"{left}_vs_{right}.mp4"
            create_comparison_video(directory/f"{left}.mp4", directory/f"{right}.mp4", output,
                                    left_label=left, right_label=right)
            comparisons.append(dict(path=str(output), media=probe_media(output)))
    report["comparisons"] = comparisons
    failure_path = directory/"failure.json"
    if failure_path.exists():
        report.setdefault("recovered_failures", []).append(json.loads(failure_path.read_text(encoding="utf-8")))
        failure_path.replace(directory/"recovered_failure.json")
    write_json(directory/"evaluation.json", report)
    return report


def summarize_reports(root):
    """Descriptive measurements only; editorial decisions live in the review report."""
    rows = []
    artifacts = []
    for path in sorted(root.glob("*/evaluation.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        for name, record in report["candidates"].items():
            timing = record["timing"]
            encoded = record.get("encoded_timing")
            caption_rows = record["captions"]
            rows.append(dict(
                sample=path.parent.name, candidate=name, words=len(timing["words"]),
                captions=len(caption_rows), heroes=sum(bool(r["hero_text"]) for r in caption_rows),
                short_word_spans=sum(r["shorter_than_frame"] for r in timing["words"]),
                low_confidence_alignment_words=sum(r["alignment_score"] is not None and r["alignment_score"] < .1 for r in timing["words"]),
                early_words=len(timing["early_words"]), missing_words=len(timing["missing_words"]),
                outside_safe_states=len(record["raster"]["raster_outside_safe_margins"]),
                frame_edge_states=len(record["raster"]["raster_touches_frame_edge"]),
                line_limit_violations=sum(len(r["resolved_lines"]) > record["layout"]["max_lines"] for r in caption_rows),
                multi_line_captions=sum(len(r["resolved_lines"]) > 1 for r in caption_rows),
                single_word_lines=sum(len(line.split()) == 1 for r in caption_rows if len(r["resolved_lines"]) > 1 for line in r["resolved_lines"]),
                max_top_change_px=max([abs(a["layout_bbox"][1]-b["layout_bbox"][1]) for a,b in zip(caption_rows, caption_rows[1:])] or [0]),
                final_hold_seconds=timing["final_hold_seconds"],
                encoded_early_words=len(encoded["early_words"]) if encoded else None,
                encoded_missing_words=len(encoded["missing_words"]) if encoded else None,
                encoded_min_delay_ms=min([r["delay_ms"] for r in encoded["words"] if r["delay_ms"] is not None] or [0]) if encoded else None,
                encoded_max_delay_ms=max([r["delay_ms"] for r in encoded["words"] if r["delay_ms"] is not None] or [0]) if encoded else None,
                output_video=record["output_video"]))
    for path in sorted(root.rglob("*.mp4")):
        artifacts.append(dict(path=str(path.relative_to(root)), bytes=path.stat().st_size, sha256=fingerprint(path)))
    summary = dict(evaluation_only=True, rows=rows, artifacts=artifacts,
                   note="No combined quality score. Null encoded fields mean no transport witness was run for that candidate. Source ASR/CTC truth requires audio review.")
    write_json(root/"measurements.json", summary)
    lines = ["# Caption candidate measured results", "", summary["note"], "",
             "| Sample | Candidate | Words / captions | Heroes | Early / missing | Outside safe | Encoded early / missing |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        encoded = "not measured" if r["encoded_early_words"] is None else f"{r['encoded_early_words']} / {r['encoded_missing_words']}"
        lines.append(f"| {r['sample']} | {r['candidate']} | {r['words']} / {r['captions']} | {r['heroes']} | {r['early_words']} / {r['missing_words']} | {r['outside_safe_states']} | {encoded} |")
    lines.extend(["", "## Videos", ""] + [f"- [{a['path']}]({a['path']})" for a in artifacts])
    from scripts.benchmark.utils import write_text_atomic
    write_text_atomic(root/"measurements.md", "\n".join(lines)+"\n")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("benchmarks/generated") / date.today().isoformat() / "caption-candidates")
    parser.add_argument("--video-id", action="append")
    parser.add_argument("--candidate", action="append", choices=CANDIDATES)
    parser.add_argument("--timing-witness", action="store_true", help="Decode a marked diagnostic copy to verify encoded word onsets")
    parser.add_argument("--summarize-only", action="store_true", help="Rebuild measurements and output inventory without rendering")
    args = parser.parse_args(argv)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    samples = [s for s in manifest["samples"] if not args.video_id or s["id"] in args.video_id]
    if not samples:
        parser.error("No matching samples")
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if args.summarize_only:
        summarize_reports(root)
        return 0
    version = subprocess.run([get_ffmpeg_exe(), "-version"], capture_output=True, text=True, check=True).stdout.splitlines()[0]
    existing = json.loads((root/"run.json").read_text(encoding="utf-8")) if (root/"run.json").exists() else {}
    run = dict(schema_version=1, evaluation_only=True, python=platform.python_version(), ffmpeg=version,
               candidates=CANDIDATES, manifest_sha256=fingerprint(args.manifest),
               evaluator_sha256=fingerprint(__file__), samples=[])
    run["samples"] = existing.get("samples", [])
    for sample in samples:
        try:
            evaluate_sample(sample, root, args.candidate or list(CANDIDATES)[:4], witness=args.timing_witness)
        except (ValueError, RuntimeError, FileNotFoundError, subprocess.CalledProcessError) as exc:
            # Per-sample boundary: retain a failure artifact and continue other clips.
            failure = dict(sample=sample, error_type=type(exc).__name__, error=str(exc))
            write_json(root/sample["id"]/"failure.json", failure)
            run.setdefault("failures", []).append(failure)
            print(f"FAILED {sample['id']}: {exc}", flush=True)
            continue
        run["samples"] = [s for s in run["samples"] if s["id"] != sample["id"]]
        run["samples"].append(dict(id=sample["id"], report=str(root/sample["id"]/"evaluation.json")))
        write_json(root/"run.json", run)
    write_json(root/"run.json", run)
    summarize_reports(root)
    return 1 if run.get("failures") else 0


if __name__ == "__main__":
    raise SystemExit(main())
