> Historical Montserrat V3 review. The current Roboto + Allura Tom-only preview is documented in [STYLE_V3_ROBOTO_REVIEW.md](STYLE_V3_ROBOTO_REVIEW.md). Bucket remains on the previous build pending visual approval.

# MAGIC_HOUR_STYLE_V3 review

V3 is opt-in. Baseline, V1, V2 and Veed artifacts are preserved. This pass changes typography and reveal behavior, with one measured placement-threshold adjustment for the larger block.

## Implementation

- `magic_hour_subtitles/typography.py`: Montserrat Bold / Allura registry entries; font optical scale, baseline shift and source metadata; cached TextRun measurement and drawing, shared by layout and renderer.
- `magic_hour_subtitles/models.py`: appended V3/tracking/baseline fields. Canonical roles are PRIMARY/HIGHLIGHT; NORMAL/EDITORIAL aliases and legacy wire values preserve V1/V2 snapshots and positional compatibility.
- `magic_hour_subtitles/styles.py`: independent frozen V3 definition and pair resolution. V1/V2 definitions are unchanged.
- `magic_hour_subtitles/layout.py`: complete-phrase slots, cumulative reveal, responsive V3 geometry including ink overhang and shadow padding. V3 uses the available safe width without also paying the legacy extra 5% reserve.
- `magic_hour_subtitles/renderer.py`: measured glyph origins, whole-run script drawing and cropped Gaussian shadow layers; no outline or colored fill.
- `magic_hour_subtitles/pipeline.py`: V3 opt-in routing, existing grouping/fitting and smart placement, conventional compositing; coincident-arrival coverage validation.
- `magic_hour_subtitles/placement.py`: configurable person-safe threshold, default unchanged at 0.30. V3 uses 0.12 because the larger opening Tom caption initially reached into the subject. Candidate generation, scoring and hysteresis are unchanged.
- `magic_hour_subtitles/compositor.py`: V3 cannot enable behind-subject rendering, including direct calls. Segmentation implementation remains available.
- `scripts/generate_baselines.py`, `scripts/evaluate_benchmarks.py`, `scripts/benchmark_utils.py`: V3 CLI paths, labels, semantic hero metadata, render-state counts and phase timings.
- `tests/test_style_v3.py`: typography/reveal/geometry/placement/CLI contracts. Existing font inventory test now permits Bold while retaining the legacy ExtraBold rendering assertion.
- Added two font binaries, Allura license, font source documentation and the V3 output directory marker.

## Typography and timing

Primary: Montserrat Bold, SIL OFL 1.1, from https://github.com/JulietaUla/Montserrat/blob/master/fonts/ttf/Montserrat-Bold.ttf; license bundled as `magic_hour_subtitles/fonts/OFL.txt`.

Highlight: Allura Regular, SIL OFL 1.1, from https://github.com/google/fonts/tree/main/ofl/allura; license bundled as `magic_hour_subtitles/fonts/OFL-Allura.txt`. ExtraBold and Instrument Serif remain available.

The `veed_script` pair has primary scale 1.0 and highlight scale 1.45. Allura's optical compensation is 1.20, making its effective em scale **1.74**. Its baseline shifts upward by **0.025 of its own em**. This accounts for the lower script x-height and long descenders. A larger 1.25 compensation was rejected because it introduced an extra portrait line.

Primary tracking is **-0.025em**; highlight tracking is **0**. TextRun stores glyph origins, advance and ink bounds. Primary glyph advances retain pair kerning and add the explicit tracking amount. Combining marks remain attached. Zero tracking draws a complete text run, preserving Allura's connections. Layout and renderer use the same cached result; no horizontal bitmap scaling occurs.

Landscapes use `round(height * 0.060)`; portraits use `round(height * 0.043)`. Normal word spacing is 0.90 times the measured space advance. Line gap is 0.16 times the base font size, added to measured ink height. Both fonts use white. Outline is zero. Black shadow alpha is 155/255, offset is rounded 0.04 times the base font size, and blur is 0.06 times that size.

Complete lines, roles, slots and placement are computed before any reveal. Future tokens are omitted from each state; previous tokens remain at full opacity and their resting scale. A normal word reveals at scale 0.98 / opacity 0.85 for 80ms, then settles at 1.0 / 1.0. A script word uses scale 0.97 for 110ms, then settles at 1.0. Each slot must leave at least 40ms settled time; shorter words appear directly. There is no overshoot, bounce, reflow or pulsing of previous words. States are clipped to the next arrival and chunk end. Each chunk clears independently.

Semantic analysis is unchanged. V3 maps the existing confident semantic candidate to HIGHLIGHT, at most once per chunk. Weak/function words receive no forced script fallback. In the reference's “say all of” sequence, V3 deliberately keeps “all” primary and retains its existing chunk boundary. In “so we had this amazing”, “amazing” receives Allura.

## Validation and reproduction

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -q
$env:HF_HUB_OFFLINE='1'
.venv\Scripts\python.exe scripts/generate_baselines.py --style-v3 --video-id tom_holland_social_anxiety_01
.venv\Scripts\python.exe scripts/generate_baselines.py --style-v3 --video-id bucket_wheel_excavator_01
.venv\Scripts\python.exe scripts/evaluate_benchmarks.py --style-v3 --comparison-videos
```

Separate generation processes avoid the previously observed cached failed CUDA model. No transcription code or model settings were changed. The host lacks `cublas64_12.dll`, so its existing small.en CPU/int8 fallback ran. Final word text and timestamps are exactly equal to the saved V2 arrays.

The complete suite passes, including frozen V1 and V2 pixel/state hashes. New tests cover opt-in isolation, registry failures and licenses, tracking advance and raster bounds, script optical metrics, one/zero highlights, cumulative visibility and chunk reset, fixed coordinates, final-phrase wrapping, responsive shadow-only RGBA, positive micro-state boundaries, short/coincident words, portrait limits, actual placement bounds and benchmark CLI paths.

The local `reports/media/audit_style_v3.py` reconstructs every benchmark caption/state, verifies cumulative visibility and fixed coordinates, checks every rendered alpha box against measured placement bounds, validates word boundaries, compares preserved artifact hashes, and fully decodes video and audio from all four final MP4s. Results are in `reports/media/style_v3_audit.json`.

Exact-time FFmpeg samples were used for the requested Tom sequences. OpenCV random seeking was unsuitable for exact timestamps on this variable-frame-rate source. The full completed “amazing” phrase, its earlier reveal steps, and “say all of” were inspected. The portrait “so much energy and money” phrase now stays within one two-line chunk; the temporary extra micro-caption was removed by using the actual safe width.

## Remaining visual differences

V3 closes the major gap in size, connected-script typography, cumulative reveal and border treatment. The primary text looks confident and the script reads as an intentional hero. Allura remains lighter and somewhat less expansive than the reference script. Veed has different phrase grouping, emphasis choices and small word-onset differences; V3 preserves the existing transcript and rejects weak heroes instead of reproducing those choices. Two discrete states are restrained but less continuous than a per-frame fade.

Placement retains its existing smart behavior. The stricter V3 overlap threshold prevents the observed larger-block collision; it does not guarantee zero subject occupancy in every possible scene. The benchmark audit reports measured overlaps and protected-head conflicts explicitly.

The Bucket source already contains colored burned-in captions, visible in both outputs. They were not removed. This limits clean typography comparisons for that clip. These visual findings are qualitative frame review, not a blinded preference study or proof of universal Veed parity.

## Final measured results

194 tests pass, including frozen V1/V2 pixel and state hashes. All four final MP4s fully decode, and preserved baseline/V1/V2/Veed video, metadata and comparison hashes remain unchanged.

| Clip | States V2 -> V3 | PNG render (s) | Overlay encode (s) | Final composite (s) | Pipeline total (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| tom_holland_social_anxiety_01 | 357 -> 262 | 7.74 -> 4.37 | 7.32 -> 5.03 | 13.00 -> 12.26 | 89.02 -> 78.48 |
| bucket_wheel_excavator_01 | 268 -> 198 | 2.95 -> 1.39 | 1.14 -> 0.95 | 3.51 -> 3.69 | 35.55 -> 36.41 |

V2 phase times are fresh full-pipeline replays written to separate files; saved V2 artifacts were preserved. These are individual same-host runs, not a controlled repeated performance study. Model initialization, CPU scheduling and vision time vary. PNG rendering includes saving images. The layout phase includes nested vision time and must not be added to the total again.

Historical saved V2 pipeline totals: Tom 111.25s; Bucket 37.26s.
Final V3 pipelines: **114.90s** combined. Comparison generation: **24.55s** separately. Combined final generation: **139.45s**, excluding development iterations and independent V2 profiling.

| Clip | Captions | Hero captions | Micro captions | Placement changes | Max person occupancy | Protected-head conflicts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| tom_holland_social_anxiety_01 | 32 | 7 | 0 | 2 | 0.1112 | 0 |
| bucket_wheel_excavator_01 | 25 | 16 | 0 | 4 | 0.0451 | 0 |

For the actual smart placement of "so we had this amazing", x("so") is **898px at first reveal and 898px at final reveal**. All previous token coordinates are identical across reveal states. The full block measures 854 x 124px in the 1886 x 1060 source.

Person occupancy is measured over full rectangular blocks, including transparent padding; it is not an ink-only collision measure. Larger V3 geometry can increase it. Both clips remain below the V3 threshold of 0.12 and have zero protected-head conflict flags.

### Exact V3 definition

```json
{
  "font_pair": "veed_script",
  "font_size_ratio": 0.06,
  "portrait_font_size_ratio": 0.043,
  "primary_tracking_em": -0.025,
  "highlight_tracking_em": 0.0,
  "word_spacing": 0.9,
  "line_gap_frac": 0.16,
  "font_color": "#FFFFFF",
  "outline_width": 0,
  "shadow_offset_frac": 0.04,
  "shadow_blur_frac": 0.06,
  "shadow_alpha": 155,
  "normal_reveal_duration": 0.08,
  "highlight_reveal_duration": 0.11,
  "normal_reveal_scale": 0.98,
  "highlight_reveal_scale": 0.97,
  "reveal_opacity": 0.85,
  "settled_scale": 1.0,
  "max_highlight_words": 1,
  "progressive_reveal": true,
  "reserve_final_phrase_geometry": true,
  "segmentation": false,
  "behind_subject": false,
  "smart_placement": true,
  "person_safe_threshold": 0.12
}
```

### Resolved typography

```json
{
  "key": "veed_script",
  "display_name": "Veed Script",
  "primary_font": {
    "key": "montserrat_bold",
    "display_name": "Montserrat Bold",
    "path": "D:\\magic-hour-intern\\magic_hour_subtitles\\fonts\\Montserrat-Bold.ttf",
    "license": "OFL-1.1",
    "optical_scale": 1.0,
    "baseline_shift_em": 0.0,
    "source": "https://github.com/JulietaUla/Montserrat"
  },
  "highlight_font": {
    "key": "allura_regular",
    "display_name": "Allura Regular",
    "path": "D:\\magic-hour-intern\\magic_hour_subtitles\\fonts\\Allura-Regular.ttf",
    "license": "OFL-1.1",
    "optical_scale": 1.2,
    "baseline_shift_em": -0.025,
    "source": "https://github.com/google/fonts/tree/main/ofl/allura"
  },
  "primary_scale": 1.0,
  "highlight_scale": 1.74,
  "pair_primary_scale": 1.0,
  "pair_highlight_scale": 1.45
}
```

Tom: primary 64px, highlight 111px, shadow offset 3px / blur 3.84px, highlight baseline shift -2.775px. Bucket: primary 37px, highlight 64px, shadow offset 1px / blur 2.22px, highlight baseline shift -1.600px. Both colors are white. Portrait margins remain 15% of width and 6% of height; both orientations have a two-line cap.

### Outputs

- [style_v3_outputs/tom_holland_social_anxiety_01.mp4](D:/magic-hour-intern/benchmarks/style_v3_outputs/tom_holland_social_anxiety_01.mp4)
- [metadata/tom_holland_social_anxiety_01_style_v3.json](D:/magic-hour-intern/benchmarks/metadata/tom_holland_social_anxiety_01_style_v3.json)
- [reports/media/tom_holland_social_anxiety_01_style_v3_comparison.mp4](D:/magic-hour-intern/benchmarks/reports/media/tom_holland_social_anxiety_01_style_v3_comparison.mp4)
- [style_v3_outputs/bucket_wheel_excavator_01.mp4](D:/magic-hour-intern/benchmarks/style_v3_outputs/bucket_wheel_excavator_01.mp4)
- [metadata/bucket_wheel_excavator_01_style_v3.json](D:/magic-hour-intern/benchmarks/metadata/bucket_wheel_excavator_01_style_v3.json)
- [reports/media/bucket_wheel_excavator_01_style_v3_comparison.mp4](D:/magic-hour-intern/benchmarks/reports/media/bucket_wheel_excavator_01_style_v3_comparison.mp4)

### Git diff

12 existing files modified: +401/-73 lines. 7 new files: two font binaries, Allura license, font source documentation, V3 tests, this review and output directory marker. Changes remain in the working tree. Generated media/metadata remain ignored under existing repository rules.


## Final shadow and script refinement

Shadow alpha increased from 140 to 155 with the same zero outline, blur and offset. The V3 font-pair highlight scale increased from 1.42 to 1.45, with unchanged 1.20 optical compensation: effective em scale 1.704 to 1.74 (+2.11%). Baseline compensation stays -0.025em. Higher pair scale 1.46 was rejected because it forced a portrait phrase to three lines. Progressive reveal and placement code are unchanged in this refinement. All 194 tests passed; all 460 states retain stable coordinates and noncolliding word ink.
