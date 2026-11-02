# Benchmarks

Entry guidance only. [docs/BENCHMARKING.md](../docs/BENCHMARKING.md) owns the
current evaluation workflow, inputs, metrics and acceptance rules.

| Area | Contents |
|---|---|
| `datasets/` | Dataset metadata and provenance |
| `manifests/` | Reproducible run inputs and labels; the canonical production manifest is `manifests/production/canonical.json` |
| `competitor/` | Curated comparison schemas and review guidance |
| `evaluations/` | Evaluation specifications and reference metrics |
| `generated/` | Ignored generated results |

New evaluations use the dedicated clips in `assets/inputs/`; do not add media
under `benchmarks/inputs/`.

## Veed comparison workflow

Compares the current pipeline with manually exported Veed automatic-subtitle
videos for the clips in the canonical manifest. Veed is not automated and no
combined quality score is produced. Run from the repository root.

```powershell
python -m scripts.diagnostics.check_benchmark_environment
python -m scripts.benchmark.generate_reference_outputs --dry-run
python -m scripts.benchmark.generate_reference_outputs
python -m scripts.benchmark.evaluate_benchmarks --comparison-videos
```

`generate_reference_outputs` accepts `--video-id <id>` (repeatable) and
`--style-mode classic|editorial|polished|dynamic`. Upload the same raw clips to
Veed, export its automatic captions without edits, and save each as
`veed_outputs/<video_id>.mp4` before evaluating. Videos and reports land in the
ignored `baseline_outputs/`, `polished_outputs/` and `reports/` folders; run
metadata goes to `metadata/`, which is not ignored, so do not commit it.
