# Podcast Placement V1

> **Current long-form extension (11 September 2026):** after podcast/talking-head
> classification, videos longer than 60 seconds enable speaker-adjacent side
> geometry. It derives a safe upper-middle proximity target from the existing
> person envelope; it is not face or mouth tracking. Person/head overlap checks,
> cut-locked stability, and the bottom-safe fallback remain authoritative. Short
> clips use the separate centered
> [short-form editorial policy](podcast-short-form/README.md). Explicit legacy
> clean presets can still use the existing safe middle/side geometry.

## Scope and activation

V1 is an opt-in, evaluation-only policy in `PodcastPlacementPlanner`. Production
`pipeline.py` still uses its existing general `PlacementPlanner`. No transcript,
classification, fusion, typography, chunking, hero, animation, or font logic changes.

```python
from magic_hour_subtitles.podcast_placement import (
    PodcastPlacementPlanner, PodcastStabilityConfig,
)

planner = PodcastPlacementPlanner(
    video, layout, category="podcast-interview",
    stability=PodcastStabilityConfig(),
)
placements, decisions = planner.plan_placements(caption_plans, analyses, layout_engine)
states = layout_engine.build_dynamic_states(caption_plans, placements)
```

Omitting `stability` preserves yesterday's behavior, including `cut_locked=False`.
When provided, V1 supersedes `cut_locked`. Category gating is unchanged. The four
anchor identifiers come from the existing layout registry: `LEFT_MIDDLE`,
`RIGHT_MIDDLE`, `CENTER_MIDDLE`, and `bottom-center-safe` (vertical center 84%).
V1 keeps the existing `PlacementPlan`/renderer contract.

## Decision policy

1. Measure the caption with the caller's existing layout engine. Score its full
   rectangle; never shrink the center-gap test or rely on a truncated width to
   represent what the renderer will draw. Clamp feasible rectangles within margins.
2. Sample up to three distinct frames within the caption's start/end interval.
   Do not borrow stale evidence from another caption. Resolve existing composition
   preferences and confidence from the local samples.
3. Score all four anchors. Prefer anchors passing body, upper-person, and edge
   safety thresholds. If none pass, choose the lowest-cost available anchor and
   expose the failure in diagnostics. A fallback is not a guarantee of empty space.
4. Keep the current anchor when it remains competitive. After the hold expires,
   switch only for meaningful score improvement. Unsafe current placements can
   escape immediately to a safe alternative, or a lower-risk alternative when
   none is safe. Do not reset stability merely because a composition label changes.
5. Missing/low-confidence evidence falls back to bottom-center. Count disagreement
   alone retains an existing safe anchor when detection confidence remains high;
   this avoids bottom/side oscillation caused by fragmented person components.

Centered speakers can use a side when the full rectangle is safer than bottom.
Off-center speakers prefer opposite free space. Two-person shots prefer a clear
center gap when it fits; otherwise scored safety wins. Exact ties favor bottom,
then composition preference, then registry order. Explicit cuts update shot
metadata once per interval between caption starts, never from overlapping caption
windows. A cut alone does not force an unnecessary switch.

## Configuration and score units

| Setting | Default | Meaning |
| --- | ---: | --- |
| `min_hold_seconds` | 3.0 s | Minimum time since the last placement change for discretionary moves |
| `improvement_threshold` | 0.20 | Required reduction in cost after the hold |
| `person_unsafe_threshold` | 0.15 | Median sampled body occupancy above this is unsafe |
| `head_unsafe_threshold` | 0.05 | Maximum sampled upper-person proxy occupancy above this is unsafe |
| `min_detection_confidence` | 0.66 | Minimum detector confidence and person-count agreement |
| `preference_bonus` | 0.04 | Small cost reduction for the composition-preferred anchor |

Cost = median person occupancy + 3 × peak upper-person occupancy + 0.25 × median
foreground occupancy + 10 for a margin violation − composition preference bonus.
The upper-person approximation reuses the general placement planner's helper;
it is **not a face detector**. Foreground contributes to cost but has no independent
hard safety threshold. An oversized caption that cannot fit is reported, not resized.

The initial 0.12 improvement threshold allowed unnecessary moves in the alternating
layout probe. Raising it to 0.20 removed those switches while retaining immediate
unsafe escapes. Hold time also serves as cooldown; no extra stateful penalty is used.

## Evaluation workflow

Run from the repository root in PowerShell:

```powershell
# Three local real excerpts, 12 seconds each; no transcription/model downloads.
.venv/Scripts/python.exe -m scripts.evaluate_podcast_placement --render

# Seven controlled layouts: centered/wide, off-center, two speakers, close-up,
# alternating composition, unsafe movement, missing detections.
.venv/Scripts/python.exe -m scripts.evaluate_podcast_placement --synthetic --render --output outputs/podcast_stability_v1/synthetic

# Additional local clips and threshold sweeps; omit --render for faster diagnostics.
.venv/Scripts/python.exe -m scripts.evaluate_podcast_placement --video path/to/clip.mp4 --duration 20 --min-hold 3 --improvement 0.20 --output outputs/podcast_stability_trial

# Focused and full regression suites.
.venv/Scripts/python.exe -m pytest tests/test_podcast_stability.py tests/test_podcast_placement.py tests/test_placement_preferences.py tests/test_phase3_placement.py tests/test_adaptive_placement.py -q -p no:cacheprovider
.venv/Scripts/python.exe -m pytest tests -q -p no:cacheprovider
```

Real defaults reuse the previous interview excerpt, the local single-speaker
benchmark, and the previous Tom excerpt. The single-speaker benchmark actually
includes interview, audience, and presentation shots; its filename is not a layout
annotation. The local `yolo11n-seg.pt` checkpoint is required. All arms use identical
standardized probe captions, measured geometry, style, timing, and visual analyses.
These are **placement probes, not speech-aligned subtitles**. This isolates placement
from unrelated model and caption-planning changes. The original speech-aligned
evaluation remains callable as `scripts.evaluate_podcast_placement.run()`.

Four arms are measured: fixed bottom-center, previous shot-locked planner, previous
per-caption planner, and V1. The existing `create_comparison_video` utility creates
fixed-bottom versus V1 and previous-shot-lock versus V1 videos. Reference artifacts
under `outputs/podcast_placement_v1` are not overwritten.

## Outputs and inspection

`outputs/podcast_stability_v1/` and its `synthetic/` subdirectory contain:

- `index.html`: comparison viewer with metric tables and links.
- `summary.json`: per-clip, per-arm aggregate counts.
- Each clip directory: `diagnostics.json`, `review.jpg`, `source.mp4`.
- With `--render`: `fixed_bottom.mp4`, `current.mp4`, `v1.mp4`,
  `fixed_bottom_vs_v1.mp4`, `current_vs_v1.mp4`.

Decision rows record caption text/time, candidate/current/final anchors, candidate
costs and risk components, rectangle, confidence, hold time, improvement, selection
reason, and shot ID. Flags identify person/head-proxy overlap, margin violations,
safe-anchor switches, rapid switches, reversals, and lack of any safe anchor.
`review.jpg` shows every caption midpoint: green V1, yellow fixed bottom. JSON flags
refer to all sampled frames, so a midpoint image need not show the flagged intrusion.

Generated outputs are ignored by Git. Use a distinct `--output` directory to retain
threshold trials. Encoding errors fail the run; comparison generation is not silently
skipped. Each run regenerates its media rather than reusing potentially stale videos.

## Evaluation results (2026-09-10)

Each real excerpt is 12 seconds with eight probe captions. Counts below are sampled
person-overlap flags, not pixel-accurate or human-labeled face collisions.

| Real excerpt | Fixed-bottom overlap captions | Previous overlap captions | V1 overlap captions | Previous switches | V1 switches |
| --- | ---: | ---: | ---: | ---: | ---: |
| Interview: off-center speaker and two-person shot | 8 | 1 | 1 | 1 | 1 |
| Mixed single-speaker/presentation benchmark | 6 | 3 | 3 | 2 | 2 |
| Tom interview | 8 | 2 | 1 | 3 | 1 |

Across real excerpts, person-overlap flags decrease from fixed-bottom's 22/24 to
V1's 5/24; the previous shot-lock planner has 6/24. V1 has four switches versus six
previously, and zero reversals versus one. The one V1 rapid switch is an intentional
unsafe escape at 1.5 seconds in the Tom clip. V1 still has two upper-person overlap
flags across these clips. No V1 margin violations were found.

In the controlled alternating-composition probe, switches decrease from 7 to 0,
reversals from 6 to 0, with zero overlap flags. Centered/wide probe overlap flags
decrease from 8 to 0. The two-speaker and off-center cases stay stable. Unsafe
movement still triggers an immediate escape. The close-up fixture retains 8/8
overlap flags: the candidate set cannot provide an empty region.

Validation: 67 focused placement tests and 8 subtests pass; the full suite passes
677 tests and 139 subtests, with two existing Pillow deprecation warnings. The 16
new V1 checks cover small/large improvements, temporal holds, safety escapes,
uncertainty versus count disagreement, stale/missing evidence, equivalent anchors,
cut accounting, centered speakers, full geometry, renderer integration, category
gating, determinism, and invalid configuration.

All 50 rendered videos were fully decoded successfully. Video timestamps are
strictly increasing, source-sized outputs retain their dimensions, comparison
videos are 720 pixels high, and durations match their source within two frames
or 0.1 seconds. Results are saved in `outputs/podcast_stability_v1/media_verification.json`.
Final saved selection metrics replay consistently for all 80 V1 caption decisions.

## Acceptance limits and next work

- Controlled layouts validate stability, not detector quality. The alternating probe
  moves the mask center between 44% and 56%; it is a boundary stress test, not a claim
  about measured detector noise amplitude.
- Real clips have no hand-annotated face/subject ground truth. Reported overlap is a
  mask/rectangle proxy, not a human-rated success score. Three excerpts are a small sample.
- Full-frame close-ups may have no safe anchor. Bottom fallback can overlap bodies,
  existing lower-thirds, logos, or on-screen text; there is no OCR in this policy.
- Person components can merge, split, or contain gestures. Confidence loss intentionally
  returns to bottom and can still cause movement. Foreground maps do not protect every
  semantically important object.
- Decisions are per caption. Late intrusions during extended caption holds and cuts
  inside a caption are not split into new placement intervals by V1. Validate those
  intervals before any production integration.
- Before the next placement category, retain this evaluation boundary, add representative
  annotated clips, define that category's protected subjects and fallback explicitly,
  and validate actual speech-aligned captions. Do not transfer podcast preferences or
  these tuned thresholds automatically to other categories.
