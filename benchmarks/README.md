# Veed benchmark workflow

This benchmark runs the current Magic Hour pipeline and compares its output with a manually exported Veed automatic-subtitle video. It does not automate Veed and does not assign a fake combined quality score.

Run all commands from the repository root. Use `python` on Windows, or replace it with `python3` on systems where that is the Python command.

## Legacy Veed manifest workflow

The commands in this section operate on the repository's existing historical
benchmark manifest. They are not the workflow for new video evaluations: use
the dedicated `assets/inputs/` clips listed below, and do not add new clips to
`benchmarks/inputs/`.

Check Python, FFmpeg, required packages, CUDA, the bundled font, benchmark directories, the manifest, and expected media files:

```powershell
python -m scripts.diagnostics.check_benchmark_environment
```

Warnings for unavailable CUDA, missing inputs, or missing Veed exports do not by themselves make the environment invalid. Missing required packages, FFmpeg, directories, the font, or a valid manifest do.

Preview the work without loading Whisper or YOLO and without writing outputs:

```powershell
python -m scripts.benchmark.generate_reference_outputs --dry-run
```

Generate one baseline while iterating:

```powershell
python -m scripts.benchmark.generate_reference_outputs --video-id talking_head_01
```

After manually exporting the matching Veed video, generate its report and optional comparison:

```powershell
python -m scripts.benchmark.evaluate_benchmarks --video-id talking_head_01 --comparison-videos
```

Benchmark artifacts are written through temporary files and promoted only after successful completion, so a failed rerun preserves the previous successful artifact.

## 1. Select evaluation videos

For new evaluation runs, use the dedicated files under `assets/inputs/` listed
below. Do not use `benchmarks/inputs/` for new evaluations, exports, or
benchmarks; that directory only contains legacy benchmark fixtures.

- Portrait: `asus_product_tech.mp4`, `dying_father_promise_story_clip.mp4`
- Landscape: `tom_holland_social_anxiety_01.mp4`,
  `how_to_speak_better_clip.mp4`, `psychology_of_discipline_clip.mp4`,
  `smriti_mandhana_emotions_interview_clip.mp4`,
  `breaking_habits_neural_trick_clip.mp4`,
  `you_are_not_lazy_motivation_clip.mp4`

Use the existing manifest workflow only for its documented historical fixture
set; do not add new evaluation inputs there.

## 2. Add manifest entries

Edit `benchmarks/manifests/production/canonical.json`:

```json
{
  "videos": [
    {
      "id": "talking_head_01",
      "input": "assets/inputs/tom_holland_social_anxiety_01.mp4",
      "category": "talking_head",
      "notes": "single centered speaker, clean background"
    }
  ]
}
```

Useful categories include `talking_head`, `moving_subject`, `busy_background`, `multiple_people`, `fast_speech`, `slow_speech`, `close_up`, `full_body`, and `scene_changes`. A video needs only its most useful category; the framework does not require every category.

IDs may contain letters, numbers, underscores, and hyphens. Every ID must be unique.

## 3. Generate current-pipeline baselines

Install the project dependencies first, then run:

```powershell
python -m scripts.benchmark.generate_reference_outputs
```

Before a full render, verify manifest paths without loading models:

```powershell
python -m scripts.benchmark.generate_reference_outputs --dry-run
```

This uses the project’s primary take-home configuration: dynamic captions, smart placement, and behind-subject compositing. It creates:

- `benchmarks/baseline_outputs/<video_id>.mp4`
- `benchmarks/metadata/<video_id>_baseline.json`

To run selected videos only:

```powershell
python -m scripts.benchmark.generate_reference_outputs --video-id talking_head_01 --video-id fast_speech_01
```

## 4. Generate Veed outputs manually

For each raw input:

1. Upload the same raw video to Veed.
2. Use Veed’s automatically generated captions.
3. Do not manually edit the captions or style.
4. Export the captioned video.
5. Save it as `benchmarks/veed_outputs/<video_id>.mp4`.

Optional Veed notes or metadata may be saved as `benchmarks/metadata/<video_id>_veed.json`. Evaluation does not require this file.

## 5. Generate reports

```powershell
python -m scripts.benchmark.evaluate_benchmarks
```

Missing Veed videos are reported but do not stop baseline evaluation. Reports are written to:

- `benchmarks/reports/<video_id>.md`
- `benchmarks/reports/summary.md`

Open both rendered videos, fill in the blank human-review table, record the top gaps, and use those observations to choose the next subtitle-system improvement.

## 6. Optional side-by-side videos

When both MP4s exist, FFmpeg can create a labelled comparison with Magic Hour audio only:

```powershell
python -m scripts.benchmark.evaluate_benchmarks --comparison-videos
```

The result is `benchmarks/reports/media/<video_id>_comparison.mp4`. Side-by-side generation is optional and never required for Markdown reports.

## Opt-in polished-mode comparison

```powershell
python -m scripts.benchmark.generate_reference_outputs --style-mode polished
python -m scripts.benchmark.generate_reference_outputs --style-mode polished --video-id tom_holland_social_anxiety_01
python -m scripts.benchmark.evaluate_benchmarks --style-mode polished --comparison-videos
```

`--style-mode` takes `classic` (default baseline), `editorial`, `polished` or
`dynamic`; each mode keeps its own artifacts. Polished paths are
`polished_outputs/<id>.mp4`, `metadata/<id>_polished.json`, and
`reports/media/<id>_polished_comparison.mp4`, relative to `benchmarks/`.

Polished mode keeps smart placement, the existing sampled vision analysis, and Whisper timing.
It disables occlusion planning and foreground mask compositing, including when
`behind_subject=True` is passed with polished mode. Segmentation code remains available to
the original pipeline; sampled occupancy masks still inform smart placement.

The normal font is Montserrat ExtraBold, with at most one Instrument Serif Italic
hero selected from a conservative semantic candidate. Weak captions have no hero.
Both fonts use white text, a shared baseline, a proportional thin outline, and
a blurred black shadow. The normal scale rises monotonically from 1.000 to 1.025
over 100 ms; short words use fewer states. Caption positions never reflow.
Grouping targets four words, with room for up to six to preserve phrases;
local boundary repairs keep connectors with their following words.
Visual parameters are centralized in `magic_hour_subtitles/styles.py`; V2 selects
`font_pair="modern_editorial"` from `magic_hour_subtitles/typography.py`.
The font registry owns file paths, license metadata, and optical scales. The pair
owns primary/highlight font keys and their relative scales (1.00/1.12).
Benchmark metadata includes the resolved typography in `configuration.typography`.

Benchmark caveat: the excavator input already contains yellow burned-in captions.
Those remain in every output. Veed also uses shorter caption groups and different
placement, so comparison reports must distinguish typography from those differences.

## Complete workflow

1. Select a dedicated source video from `assets/inputs/`; do not add new
   evaluation media under `benchmarks/inputs/`.
2. Add them to `benchmark_manifest.json`.
3. Run baseline generation.
4. Upload the same raw videos to Veed.
5. Use Veed automatic captions without manual edits.
6. Export the Veed videos.
7. Put them in `veed_outputs/` using matching IDs.
8. Run evaluation.
9. Review the generated comparison reports.
10. Decide which part of the subtitle system to improve next.
