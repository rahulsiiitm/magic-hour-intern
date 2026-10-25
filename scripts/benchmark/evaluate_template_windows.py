"""Matched-window visual evaluation for one caption template across revisions.

Evaluation-only tooling; production never imports it. Windows come from
``benchmarks/manifests/visual/template_windows.json``. Every render goes through
the production CLI, optionally from another git revision (``--code-ref``), so
before/after comparisons use the real pipeline of each revision. Outputs stay
under the ignored ``benchmarks/generated/`` tree, organized by date: prepared
windows in ``inputs/template-windows/`` and each run in ``<YYYY-MM-DD>/<label>/``.
``render`` dates a bare label with today's date; other commands take the dated
label it prints. Comparisons and sheets are written inside the "after" run.

    python -m scripts.benchmark.evaluate_template_windows prepare
    python -m scripts.benchmark.evaluate_template_windows render --label rev7 --code-ref 9b1a578
    python -m scripts.benchmark.evaluate_template_windows render --label rev8
    python -m scripts.benchmark.evaluate_template_windows sheets --label 2026-10-15/rev8
    python -m scripts.benchmark.evaluate_template_windows compare --before 2026-10-15/rev7 --after 2026-10-15/rev8
    python -m scripts.benchmark.evaluate_template_windows accents --labels 2026-10-15/rev7 2026-10-15/rev8
    python -m scripts.benchmark.evaluate_template_windows competitors --label 2026-10-15/rev8 --times 1.4 3.5 5.6 9.4
    python -m scripts.benchmark.evaluate_template_windows probe --label 2026-10-15/rev8

A zero exit code is not visual acceptance; review the sheets and videos.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from datetime import date
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
sys.path.insert(0, str(ROOT))

from magic_hour_subtitles._0_media.ffmpeg import get_ffmpeg_exe, get_video_info, get_video_stream_format, run_ffmpeg  # noqa: E402
from magic_hour_subtitles._0_media.identity import media_sha256  # noqa: E402

MANIFEST = ROOT / "benchmarks/manifests/visual/template_windows.json"
OUTPUT = ROOT / "benchmarks/generated"
INPUTS = OUTPUT / "inputs/template-windows"
PHONE_WIDTH = {"portrait": 220, "landscape": 390}  # approximate on-phone display width


def windows(manifest: Path, only: list[str] | None):
    data = json.loads(manifest.read_text(encoding="utf-8"))
    selected = [w for w in data["windows"] if not only or w["id"] in only]
    if only and len(selected) != len(set(only)):
        raise SystemExit(f"Unknown window id in {only}")
    return data, selected


def prepare(args):
    data, selected = windows(args.manifest, args.window)
    folder = args.inputs
    folder.mkdir(parents=True, exist_ok=True)
    for w in selected:
        source = ROOT / w["source"]
        if media_sha256(source) != w["source_sha256"]:
            raise SystemExit(f"{w['id']}: source content differs from manifest ({source})")
        if not w["start"] and not w["duration"]:
            shutil.copy2(source, folder / f"{w['id']}.mp4")  # whole source, unchanged
        else:
            seek = ["-ss", f"{w['start']}"] if w["start"] else []
            length = ["-t", f"{w['duration']}"] if w["duration"] else []
            run_ffmpeg("-y", *seek, "-i", str(source), *length, *data["cut"]["video"], *data["cut"]["audio"],
                       str(folder / f"{w['id']}.mp4"))
        digest = media_sha256(folder / f"{w['id']}.mp4")
        expected = w.get("window_sha256")
        print(w["id"], digest, "" if expected in (None, digest) else
              "WARNING: differs from the recorded cut (encoder build?); results may not match recorded evaluations")


# Runtime package names, current first. Revisions before the package rename
# ship `src`; keep it while before/after comparisons span that rename.
PACKAGES = ("magic_hour_subtitles", "src")


def _package(tree: Path) -> str:
    """Runtime package of a checkout or exported revision."""
    return next((name for name in PACKAGES if (tree / name / "__init__.py").is_file()), PACKAGES[0])


def _code_tree(ref: str, tmp: Path) -> Path:
    """Export a git revision's runtime tree; reuse the local YOLO weights (no download)."""
    package = next((name for name in PACKAGES if subprocess.run(
        ["git", "cat-file", "-e", f"{ref}:{name}/__init__.py"], cwd=ROOT).returncode == 0), None)
    if package is None:
        raise SystemExit(f"{ref}: no runtime package ({' or '.join(PACKAGES)})")
    archive = subprocess.run(["git", "archive", ref, package, "assets/fonts", "assets/models", "pyproject.toml"],
                             cwd=ROOT, check=True, capture_output=True).stdout
    subprocess.run(["tar", "-x", "-C", str(tmp)], input=archive, check=True)
    weights = ROOT / "assets/models/yolo11n-seg.pt"
    if not weights.is_file():
        raise SystemExit("assets/models/yolo11n-seg.pt is required; refusing a model download")
    # Older revisions only look for the weights in their working directory.
    shutil.copy2(weights, tmp / weights.name)
    return tmp


def render(args):
    if args.runtime_directory and (args.code_ref or args.working_changes):
        raise SystemExit('--runtime-directory cannot be combined with a revision patch')
    if args.plan_only and not args.fixed_speech:
        raise SystemExit('--plan-only requires --fixed-speech')
    _, selected = windows(args.manifest, args.window)
    if "/" not in args.label:
        args.label = f"{date.today().isoformat()}/{args.label}"
    out = args.output / args.label
    out.mkdir(parents=True, exist_ok=True)
    print("run", args.label)
    with tempfile.TemporaryDirectory() as tmp:
        cwd = (args.runtime_directory.resolve() if args.runtime_directory else
               _code_tree(args.code_ref, Path(tmp)) if args.code_ref else ROOT)
        package = _package(cwd)
        if args.working_changes:
            if not args.code_ref:
                raise SystemExit('--working-changes requires --code-ref')
            if package != _package(ROOT):
                raise SystemExit('--working-changes needs a --code-ref with the same package name')
            patch = subprocess.run(['git', 'diff', '--', package], cwd=ROOT,
                                   check=True, capture_output=True).stdout
            subprocess.run(['git', 'apply', '--'], cwd=cwd, input=patch, check=True)
        for w in selected:
            source = (args.inputs / f"{w['id']}.mp4").resolve()
            if not source.is_file():
                raise SystemExit(f"{w['id']}: run 'prepare' first")
            target = (out / f"{w['id']}.mp4").resolve()
            command = [sys.executable, "-m", package, str(source), "-o", str(target), "--subtitle-mode", "creative",
                       "--caption-style-preset", args.template, "--no-ai-creative", "--no-ai-vision",
                       "--caption-diagnostics", *(["--preset", args.platform] if args.platform else [])]
            if args.fixed_speech:
                # Run the same CLI/layout/export with frozen speech; never replay
                # old geometry when evaluating a placement change.
                speech = (args.fixed_speech / f"{w['id']}.creative-plan.json").resolve()
                if not speech.is_file():
                    raise SystemExit(f"Missing fixed speech plan: {speech}")
                wrapper = """
import json, sys
from contextlib import ExitStack
from unittest.mock import patch
from magic_hour_subtitles._0_media.identity import media_sha256
from magic_hour_subtitles._2_speech.canonical_speech import CanonicalSpeechPlan, CanonicalWord, SpeechProvenance
from magic_hour_subtitles.core.models import Word
data = json.loads(open(sys.argv.pop(1), encoding='utf-8').read())
plan_only = sys.argv.pop(1) == 'plan-only'
cache_path = sys.argv.pop(1)
if data['execution']['source_sha256'] != media_sha256(sys.argv[1]):
    raise ValueError('Fixed speech source identity differs from input')
words = [Word(text, start, end) for c in data['captions']
         for text, start, end in zip(c['words'], c['word_starts'], c['word_ends'])]
provenance = SpeechProvenance(asr_engine='fixed-benchmark', asr_package_version='',
    requested_model='fixed', requested_device='cpu', requested_compute_type='',
    fallback_model='', effective_model='fixed', effective_device='cpu', effective_compute_type='',
    language='en', speech_timing=True, prompt_fingerprint=None, script_correction_applied=False,
    script_content_hash=None, alignment_applied=False, alignment_model='', alignment_revision='',
    alignment_language='en', alignment_state='frozen', normalization_stages=())
speech = CanonicalSpeechPlan('speech-plan.v1', 'en',
    tuple(CanonicalWord.from_legacy(i, word) for i, word in enumerate(words)), provenance)
with ExitStack() as stack:
    stack.enter_context(patch('magic_hour_subtitles.pipeline.build_canonical_speech_plan', return_value=speech))
    if plan_only:
        stack.enter_context(patch('magic_hour_subtitles.pipeline.compose', side_effect=lambda **kw: kw['output_path']))
    if cache_path:
        from magic_hour_subtitles._1_understanding.analysis_cache import AnalysisCache
        stack.enter_context(patch('magic_hour_subtitles._1_understanding.vision.AnalysisCache',
                                  return_value=AnalysisCache(cache_path)))
    from magic_hour_subtitles.cli import main
    from magic_hour_subtitles.pipeline import run_pipeline as run
    def measured_run(config, **kwargs):
        def save(diagnostics):
            from dataclasses import asdict
            from pathlib import Path
            payload = dict(processing_seconds=diagnostics.processing_seconds,
                occupancy=diagnostics.occupancy, analysis_cache=diagnostics.analysis_cache,
                placements=[asdict(p.placement) | dict(start=p.caption_plan.caption.start,
                    end=p.caption_plan.caption.end, reason=p.change_reason,
                    degraded=p.degraded) for p in diagnostics.placement_plans])
            Path(config.output_video).with_suffix('.metrics.json').write_text(json.dumps(payload,indent=2))
        return run(config,diagnostics_callback=save,**kwargs)
    stack.enter_context(patch('magic_hour_subtitles.pipeline.run_pipeline', side_effect=measured_run))
    main()
"""
                command = [sys.executable, "-c", wrapper.replace(PACKAGES[0], package), str(speech),
                           'plan-only' if args.plan_only else 'export',
                           str(args.shared_analysis_cache.resolve()) if args.shared_analysis_cache else '',
                           *command[3:]]
            with (out / f"{w['id']}.log").open("w", encoding="utf-8") as log:
                code = subprocess.run(command, cwd=cwd, stdout=log, stderr=subprocess.STDOUT).returncode
            print(w["id"], "exit", code)
            if code:
                raise SystemExit(f"{w['id']}: render failed; see {out / (w['id'] + '.log')}")


def _frame(video: Path, time: float, width: int):
    from PIL import Image
    with tempfile.TemporaryDirectory() as tmp:
        png = Path(tmp) / "f.png"
        # Millisecond rounding can seek just past an exact frame boundary and
        # capture the next block. Keep precision with a one-microsecond cushion.
        subprocess.run([get_ffmpeg_exe(), "-loglevel", "error", "-y", "-ss", f"{max(0., time - 1e-6):.9f}", "-i", str(video),
                        "-frames:v", "1", "-vf", f"scale={width}:-2:flags=area", str(png)], check=True)
        return Image.open(png).convert("RGB")


def _tile(images, columns, path):
    from PIL import Image
    w, h = images[0].size
    rows = (len(images) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * (w + 4), rows * (h + 4)), (40, 40, 40))
    for i, image in enumerate(images):
        sheet.paste(image, ((i % columns) * (w + 4), (i // columns) * (h + 4)))
    sheet.save(path)
    print(path)


def sheets(args):
    from PIL import ImageDraw
    _, selected = windows(args.manifest, args.window)
    folder = args.output / args.label
    for w in selected:
        vid_path = folder / f"{w['id']}.mp4"
        info = get_video_info(vid_path)
        captions = json.loads((folder / f"{w['id']}.creative-plan.json").read_text(encoding="utf-8"))["captions"]
        tiles = []
        for i, c in enumerate(captions):
            # Just before the block's last word ends: the caption is fully revealed.
            time = min(max(c["start"], c["word_ends"][-1] - .02), max(0., info.duration - 0.08))
            image = _frame(vid_path, time, PHONE_WIDTH[w["orientation"]])
            draw = ImageDraw.Draw(image)
            draw.rectangle((0, 0, image.width, 14), fill=(0, 0, 0))
            draw.text((3, 1), f"#{i} {time:.2f}s {' '.join(c['words'])[:50]}", fill=(255, 255, 0))
            tiles.append(image)
        _tile(tiles, 9 if w["orientation"] == "portrait" else 4, folder / f"{w['id']}_sheet.png")


def compare(args):
    _, selected = windows(args.manifest, args.window)
    out = args.output / args.after / "compare"
    out.mkdir(parents=True, exist_ok=True)
    font = str(ROOT / "assets/fonts/Inter/static/Inter_24pt-Bold.ttf").replace("\\", "/").replace(":", "\\:")
    for w in selected:
        width = 540 if w["orientation"] == "portrait" else 960
        label = (f"scale={width}:-2,drawtext=fontfile='{font}':text='%s':x=16:y=16:fontsize=28:"
                 "fontcolor=yellow:box=1:boxcolor=black@0.6:boxborderw=8")
        stack = "hstack" if w["orientation"] == "portrait" else "vstack"
        graph = (f"[0:v]{label % args.before.upper()}[a];[1:v]{label % args.after.upper()}[b];"
                 f"[a][b]{stack}=inputs=2[v]")
        target = out / f"{w['id']}_{Path(args.before).name}_vs_{Path(args.after).name}.mp4"
        run_ffmpeg("-y", "-i", str(args.output / args.before / f"{w['id']}.mp4"),
                   "-i", str(args.output / args.after / f"{w['id']}.mp4"), "-filter_complex", graph,
                   "-map", "[v]", "-map", "1:a?", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
                   "-profile:v", "high", "-movflags", "+faststart", "-c:a", "aac", "-b:a", "160k", str(target))
        print(target)


def comparison_sheets(args):
    """Compare changed layouts at identical caption clocks, including brief blocks."""
    from PIL import ImageDraw
    _, selected = windows(args.manifest, args.window)
    out = args.output / args.after / 'sheets'
    out.mkdir(parents=True, exist_ok=True)
    for window in selected:
        frames = []
        before = args.output / args.before
        after = args.output / args.after
        captions = json.loads((before / f"{window['id']}.creative-plan.json").read_text(encoding='utf-8'))['captions']
        for number, caption in enumerate(captions):
            # Stay two display frames away from a replacement boundary. A
            # centisecond seek can otherwise show the next block's entrance
            # after fractional-rate video is encoded onto its output clock.
            time = max(caption['start'], caption['word_ends'][-1] - .075)
            for label, folder in ((args.before, before), (args.after, after)):
                frame = _frame(folder / f"{window['id']}.mp4", time, PHONE_WIDTH[window['orientation']])
                draw = ImageDraw.Draw(frame)
                draw.rectangle((0, 0, frame.width, 16), fill='black')
                draw.text((3, 2), f'{label} #{number} {time:.2f}s', fill='yellow')
                frames.append(frame)
        slug = f"{args.before}_vs_{args.after}".replace('/', '_').replace('\\', '_')
        _tile(frames, 4 if window['orientation'] == 'landscape' else 6,
              out / f"{window['id']}_{slug}.png")


def accents(args):
    """Compare exported highlights against independently annotated stress words."""
    from magic_hour_subtitles.core.models import Caption, Word
    from magic_hour_subtitles._3_creative.planning.caption_analysis import analyze_captions
    from magic_hour_subtitles._2_speech.prominence import analyze_word_prominence
    from magic_hour_subtitles._2_speech.caption_chunker import spoken_phrase_ranges
    _, selected = windows(args.manifest, args.window)
    report = {}
    lines = ['# Acoustic stress and rendered highlights', '',
             'RMS is measured on the source soundtrack, which may contain music. '
             'Pitch is n/a when periodic evidence is insufficient. '
             'Duration is normalized per estimated syllable for ranking. '
             'Speech times are frozen to the first label; all labels must match.', '']
    for w in selected:
        source = args.inputs / f"{w['id']}.mp4"
        source_hash = media_sha256(source)
        if w.get('window_sha256') and source_hash != w['window_sha256']:
            raise ValueError(f"{w['id']}: source differs from the manifest window")
        exports, highlights = {}, {}
        for label in args.labels:
            caps = json.loads((args.output / label / f"{w['id']}.creative-plan.json").read_text(encoding="utf-8"))["captions"]
            exports[label] = [Word(t,s,e) for c in caps
                              for t,s,e in zip(c['words'],c['word_starts'],c['word_ends'])]
            highlights[label] = {(c['words'][k],c['word_starts'][k],c['word_ends'][k])
                                 for c in caps for k in c['primary_span']}
        words = exports[args.labels[0]]
        if any([(x.text,x.start,x.end) for x in row] != [(x.text,x.start,x.end) for x in words]
               for row in exports.values()):
            raise ValueError(f"{w['id']}: caption words/timestamps changed across labels")
        scores = analyze_word_prominence(source, analyze_captions([Caption(words)]), acoustic_primary=True)[0]
        rows = []
        annotations = w.get('expected_stress', [])
        phrases = spoken_phrase_ranges(words)
        if annotations and len(annotations) != len(phrases):
            raise ValueError(f"{w['id']}: expected stress labels do not cover every phrase")
        lines += [f"## {w['id']}", '',
                  '| Phrase | Audio winner | RMS dBFS | Pitch rise st | Duration ms | ' +
                  ' | '.join(args.labels) + ' | Hand label | Agreement (' + args.labels[-1] + ') |',
                  '|---|---|---:|---:|---:|' + '---|' * (len(args.labels) + 2)]
        for number, phrase in enumerate(phrases, 1):
            winner = next(i for i in phrase if scores[i].selected)
            signal = scores[winner]
            valid = signal.acoustic_confidence > 0
            accented = {label: [words[i].text for i in phrase if
                               (words[i].text,words[i].start,words[i].end) in keys]
                        for label,keys in highlights.items()}
            row = dict(phrase=number,start=words[phrase.start].start,
                       text=' '.join(words[i].text for i in phrase),
                       audio_winner=words[winner].text if valid else None,
                       fallback_winner=words[winner].text if not valid else None,
                       acoustic_score=signal.acoustic_score, confidence=signal.acoustic_confidence,
                       rms_dbfs=signal.rms_dbfs, pitch_rise_semitones=signal.pitch_rise_semitones,
                       duration_seconds=signal.duration_seconds, highlights=accented,
                       words=[dict(text=words[i].text,start=words[i].start,end=words[i].end,
                                   rms_dbfs=scores[i].rms_dbfs,pitch_rise_semitones=scores[i].pitch_rise_semitones,
                                   duration_seconds=scores[i].duration_seconds,
                                   acoustic_score=scores[i].acoustic_score,confidence=scores[i].acoustic_confidence)
                              for i in phrase])
            annotation = annotations[number - 1] if annotations else None
            if annotation and annotation['phrase'] != row['text']:
                raise ValueError(f"{w['id']}: phrase {number} differs from its hand label")
            normalize = lambda text: text.strip('.,!?').casefold()
            expected = annotation['words'] if annotation else []
            # Acceptance compares saved export choices with labels, never with
            # a second invocation of the selector that produced those choices.
            row['expected_stress'] = expected
            row['annotation'] = annotation['annotation'] if annotation else None
            row['agreement'] = {label: (len(accented[label]) == 1 and
                normalize(accented[label][0]) in {normalize(x) for x in expected})
                if annotation else None for label in args.labels}
            rows.append(row)
            pitch = f'{signal.pitch_rise_semitones:+.1f}' if signal.pitch_rise_semitones is not None else 'n/a'
            rms = f'{signal.rms_dbfs:.1f}' if valid else 'n/a'
            lines.append(f"| {number}. {row['text']} | {row['audio_winner'] or 'unreliable interval'} | "
                         f"{rms} | {pitch} | {signal.duration_seconds*1000:.0f} | " +
                         ' | '.join(', '.join(accented[label]) or 'none' for label in args.labels) +
                         ' | ' + (' / '.join(expected) or 'unlabelled') + ' | ' +
                         ('yes' if row['agreement'][args.labels[-1]] else
                          'no' if annotation else 'n/a') + ' |')
        agreement = {label: sum(r['agreement'][label] is True for r in rows)
                     for label in args.labels} if annotations else None
        report[w['id']] = dict(source_sha256=source_hash, phrases=rows,
                              agreement=agreement, labelled_phrases=len(annotations))
        print(w['id'], {label: sum(bool(r['highlights'][label]) for r in rows) for label in args.labels},
              'covered phrases /',len(rows))
        lines.append('')
        if annotations:
            lines += ['Hand-label agreement: ' + ', '.join(
                f'{label} {agreement[label]}/{len(rows)}' for label in args.labels) + '.', '']
    path = args.output / args.labels[-1] / f"accents_{'_vs_'.join(Path(l).name for l in args.labels)}.json"
    path.write_text(json.dumps(report, indent=1), encoding="utf-8")
    path.with_suffix('.md').write_text('\n'.join(lines),encoding='utf-8')
    print(path)


def competitors(args):
    from PIL import ImageDraw
    _, selected = windows(args.manifest, args.window)
    for w in selected:
        exports = w.get("competitor_exports")
        if not exports:
            continue
        columns = [(args.label, args.output / args.label / f"{w['id']}.mp4", lambda t: t)]
        columns += [(e["vendor"], ROOT / e["path"], lambda t, o=e["offset_seconds"]: w["start"] + t + o)
                    for e in exports if (ROOT / e["path"]).is_file()]
        tiles = []
        for time in args.times:
            for name, path, clock in columns:
                image = _frame(path, clock(time), PHONE_WIDTH[w["orientation"]])
                draw = ImageDraw.Draw(image)
                draw.rectangle((0, 0, image.width, 14), fill=(0, 0, 0))
                draw.text((3, 1), f"{name}  source {w['start'] + time:.2f}s", fill=(255, 255, 0))
                tiles.append(image)
        _tile(tiles, len(columns), args.output / args.label / f"{w['id']}_competitors.png")


def probe(args):
    from magic_hour_subtitles._5_render.export import validate_exported_video
    _, selected = windows(args.manifest, args.window)
    for w in selected:
        video = args.output / args.label / f"{w['id']}.mp4"
        info, stream = get_video_info(video), get_video_stream_format(video)
        validate_exported_video(video, require_audio=True)
        data = video.read_bytes()
        print(w["id"], stream.codec, stream.profile, stream.pixel_format, f"{info.width}x{info.height}",
              f"{info.duration:.2f}s", "faststart" if data.find(b"moov") < data.find(b"mdat") else "moov-at-end")


def placement_report(args):
    """Report sealed block axes; changing block height is not a position move."""
    _, selected = windows(args.manifest, args.window)
    folder = args.output / args.label
    report, lines = {}, [f"# {args.label} placement", ""]
    for window in selected:
        data = json.loads((folder / f"{window['id']}.creative-plan.json").read_text(encoding='utf-8'))
        video = data['execution']['execution_video_info']['fields']
        rows, previous, changes = [], None, []
        for i, caption in enumerate(data['captions']):
            p = caption['placement']
            if p is None:
                raise ValueError(f"{window['id']} block {i}: missing sealed placement")
            cx, cy = p['x']+p['width']/2, p['y']+p['height']/2
            axis = (p['name'],cx,cy)
            changed = previous is not None and (axis[0] != previous[0] or
                abs(cx-previous[1]) > 1 or abs(cy-previous[2]) > 1)
            row = dict(block=i,start=caption['start'],text=' '.join(caption['words']),
                side=p['name'],center_x=cx,line_y=cy,line_y_fraction=round(cy/video['height'],4),
                block_height=p['height'],position_changed=changed,reason=p['change_reason'],
                degraded=p['degraded'],fallback_reason=p['fallback_reason'],
                side_changed=previous is not None and axis[0] != previous[0],
                line_changed=previous is not None and abs(cy-previous[2]) > 1)
            rows.append(row)
            if changed:
                changes.append(dict(block=i,reason=p['change_reason']))
            previous = axis
        report[window['id']] = dict(position_changes=len(changes),
            side_changes=sum(r['side_changed'] for r in rows),
            line_changes=sum(r['line_changed'] for r in rows),
            degraded_blocks=sum(r['degraded'] for r in rows),changes=changes,blocks=rows)
        lines += [f"## {window['id']}: {len(changes)} position changes", "",
                  "| Block | Start | Side | Reading line (px / frame) | Block height | Reason | Degraded reason | Text |",
                  "|---|---|---|---|---|---|---|---|"]
        lines += [f"| {r['block']} | {r['start']:.2f}s | {r['side']} | {r['line_y']:.1f} / {r['line_y_fraction']:.1%} | {r['block_height']} | {r['reason']} | {r['fallback_reason'] if r['degraded'] else '-'} | {r['text'].replace('|','/')} |" for r in rows]
        lines += ["",f"[Video]({(folder / (window['id']+'.mp4')).resolve().as_posix()})",""]
        lines += [f"[Comparison: {p.stem}]({p.resolve().as_posix()})" for p in
                  sorted((args.output/args.label/'compare').glob(f"{window['id']}_*_vs_{Path(args.label).name}.mp4"))]
        lines += ["",f"![Phone sheet]({(folder / (window['id']+'_sheet.png')).resolve().as_posix()})",""]
        print(window['id'],len(changes),'changes',changes)
    (folder/'placement-report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    (folder/'placement-report.md').write_text('\n'.join(lines),encoding='utf-8')
    print(folder/'placement-report.md')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--inputs", type=Path, default=INPUTS, help="Prepared window clips")
    parser.add_argument("--window", action="append", help="Limit to one window id (repeatable)")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare", help="Cut manifest windows from verified sources")
    p = commands.add_parser("render", help="Render windows through the production CLI")
    p.add_argument("--label", required=True)
    p.add_argument("--template", default="redline_kinetic")
    p.add_argument("--code-ref", help="Render with another git revision's runtime code")
    p.add_argument('--runtime-directory', type=Path,
                   help='Run a local worktree or captured runtime snapshot without changing it')
    p.add_argument('--shared-analysis-cache', type=Path,
                   help='Reuse a content-addressed sampled-analysis cache during fixed-speech comparisons')
    p.add_argument("--working-changes", action="store_true",
                   help="Apply the uncommitted runtime diff to --code-ref (e.g. a separate template branch)")
    p.add_argument("--fixed-speech", type=Path,
                   help="Directory of matching sealed plans; freeze words/times but recompute layout")
    p.add_argument('--plan-only', action='store_true',
                   help='With --fixed-speech, seal recomputed plans without exporting video')
    p.add_argument("--platform", choices=["tiktok", "reels", "shorts"])
    for name in ("sheets", "probe", "placement-report"):
        commands.add_parser(name).add_argument("--label", required=True)
    p = commands.add_parser("compare", help="Labelled side-by-side videos")
    p.add_argument("--before", required=True)
    p.add_argument("--after", required=True)
    p = commands.add_parser('comparison-sheets', help='Before/after frames at identical caption clocks')
    p.add_argument('--before', required=True)
    p.add_argument('--after', required=True)
    commands.add_parser("accents", help="Accent words per caption with measured stress").add_argument(
        "--labels", nargs="+", required=True)
    p = commands.add_parser("competitors", help="Matched-timestamp sheets against local vendor exports")
    p.add_argument("--label", required=True)
    p.add_argument("--times", nargs="+", type=float, required=True, help="Window-relative seconds")
    args = parser.parse_args()
    {"prepare": prepare, "render": render, "sheets": sheets, "comparison-sheets": comparison_sheets,
     "compare": compare, "accents": accents,
     "competitors": competitors, "probe": probe, "placement-report": placement_report}[args.command](args)


if __name__ == "__main__":
    main()
