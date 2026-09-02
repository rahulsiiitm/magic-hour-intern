# Veed benchmark workflow

This benchmark runs the current Magic Hour pipeline and compares its output with a manually exported Veed automatic-subtitle video. It does not automate Veed and does not assign a fake combined quality score.

Run all commands from the repository root. Use `python` on Windows, or replace it with `python3` on systems where that is the Python command.

## Recommended first-video workflow

Check Python, FFmpeg, required packages, CUDA, the bundled font, benchmark directories, the manifest, and expected media files:

```powershell
python scripts/check_benchmark_environment.py
```

Warnings for unavailable CUDA, missing inputs, or missing Veed exports do not by themselves make the environment invalid. Missing required packages, FFmpeg, directories, the font, or a valid manifest do.

Preview the work without loading Whisper or YOLO and without writing outputs:

```powershell
python scripts/generate_baselines.py --dry-run
```

Generate one baseline while iterating:

```powershell
python scripts/generate_baselines.py --video-id talking_head_01
```

After manually exporting the matching Veed video, generate its report and optional comparison:

```powershell
python scripts/evaluate_benchmarks.py --video-id talking_head_01 --comparison-videos
```

Benchmark artifacts are written through temporary files and promoted only after successful completion, so a failed rerun preserves the previous successful artifact.

## 1. Add raw videos

Copy each raw video into `benchmarks/inputs/`.

## 2. Add manifest entries

Edit `benchmarks/benchmark_manifest.json`:

```json
{
  "videos": [
    {
      "id": "talking_head_01",
      "input": "benchmarks/inputs/talking_head_01.mp4",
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
python scripts/generate_baselines.py
```

Before a full render, verify manifest paths without loading models:

```powershell
python scripts/generate_baselines.py --dry-run
```

This uses the project’s primary take-home configuration: dynamic captions, smart placement, and behind-subject compositing. It creates:

- `benchmarks/baseline_outputs/<video_id>.mp4`
- `benchmarks/metadata/<video_id>_baseline.json`

To run selected videos only:

```powershell
python scripts/generate_baselines.py --video-id talking_head_01 --video-id fast_speech_01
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
python scripts/evaluate_benchmarks.py
```

Missing Veed videos are reported but do not stop baseline evaluation. Reports are written to:

- `benchmarks/reports/<video_id>.md`
- `benchmarks/reports/summary.md`

Open both rendered videos, fill in the blank human-review table, record the top gaps, and use those observations to choose the next subtitle-system improvement.

## 6. Optional side-by-side videos

When both MP4s exist, FFmpeg can create a labelled comparison with Magic Hour audio only:

```powershell
python scripts/evaluate_benchmarks.py --comparison-videos
```

The result is `benchmarks/reports/media/<video_id>_comparison.mp4`. Side-by-side generation is optional and never required for Markdown reports.

## Complete workflow

1. Put raw videos in `inputs/`.
2. Add them to `benchmark_manifest.json`.
3. Run baseline generation.
4. Upload the same raw videos to Veed.
5. Use Veed automatic captions without manual edits.
6. Export the Veed videos.
7. Put them in `veed_outputs/` using matching IDs.
8. Run evaluation.
9. Review the generated comparison reports.
10. Decide which part of the subtitle system to improve next.
