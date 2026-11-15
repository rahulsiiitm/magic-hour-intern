# Competitor Caption Benchmark

This is evaluation-only infrastructure. It never runs from the production
pipeline and does not change placement, speech, emphasis, typography, motion,
layout, rendering, or CreativePlan behavior.

## Layout

```text
benchmarks/manifests/competitor/captions.json   # the clip set
benchmarks/competitor/README.md                 # this guide
benchmarks/generated/competitor/reports/        # generated, ignored
benchmarks/generated/competitor/comparisons/    # generated, ignored
benchmarks/competitor_outputs/<vendor>/<clip-id>.mp4
```

The manifest currently selects six canonical clips from `assets/inputs/`.
Vendors are arbitrary directory names; VEED is documented as the current
template-based baseline, not as a verified smart-placement system.

## Add a competitor

Create `benchmarks/competitor_outputs/<vendor>/`, then place the manually
exported video at `<clip-id>.mp4`. The export must use the exact source clip
from the manifest and automatic captions without manually correcting captions.
No vendor name is hardcoded in the framework.

## Commands

```powershell
# Validate the manifest and print the exact source set.
python -m scripts.benchmark.evaluate_competitor_captions --list

# Generate Magic Hour evaluation output and diagnostics.
python -m scripts.benchmark.evaluate_competitor_captions --run-magic-hour

# Build available Original | Magic Hour | vendor comparisons.
python -m scripts.benchmark.evaluate_competitor_captions --compare

# Generate review contact sheets and placement evidence images.
python -m scripts.benchmark.evaluate_competitor_captions --review

# Run all evaluation stages.
python -m scripts.benchmark.evaluate_competitor_captions --all
```

Generated reports include per-clip media metadata, duration differences,
Magic Hour CreativePlan/placement/prominence diagnostics, reveal-delay
statistics, emphasis-review rows, speaker/conversation limitations, and any
available vendor columns. Missing vendor exports are reported, not fabricated.

## What is and is not measured

Magic Hour exposes existing plan, placement, occupancy, temporal, prominence,
word timing, and visual reveal fields. Candidate-level details are reported
only when the current route already provides them. The benchmark does not
invent a placement-quality score or infer speaker identity from appearance.

Human review remains dimension-specific: placement, predictability, timing,
emphasis, and style are separate fields in the review template.
