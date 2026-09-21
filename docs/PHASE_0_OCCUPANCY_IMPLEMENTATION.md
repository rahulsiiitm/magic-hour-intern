# Phase 0 Implementation Report: OccupancyTrack & Modal Collision Avoidance

**Authoritative Architecture Target:** `EMOTION_AND_PLACEMENT_REWIRE.md`  
**Status:** **`PHASE 0 — PRODUCTION COMPLETE`**
**Date:** September 19, 2026 (Day 18 canonical integration closeout)

**Subsequent placement design:** [Spatiotemporal placement migration](SPATIOTEMPORAL_PLACEMENT_ARCHITECTURE.md) reuses these occupancy contracts. This Phase 0 report remains historical implementation evidence; the new engine is not yet production-authoritative.

---

## 1. Summary

Phase 0 introduces the **`OccupancyTrack`** subsystem — the first architectural vertical slice defined in `EMOTION_AND_PLACEMENT_REWIRE.md`. Its purpose is to provide sparse, time-bounded visual occupancy evidence to Layer 3 placement planners, making modal and persistent overlay collisions structurally avoidable.

Evidence is separated deliberately: Sections 2–4 describe detector/subsystem
verification, Section 5 preserves historical isolated-placement verification,
and Section 6 records the canonical production integration gate.

### Key Capabilities Introduced:
1. **Time-Aware Occupancy Contracts**: Immutable `OccupancyRegion`, `OccupancyTrack`, `OccupancyEvaluation`, and `OccupancyClass` (`FREE`, `COSTLY`, `FORBIDDEN`) under `src/_1_understanding/occupancy/`.
2. **Dual-Pass Visual Detectors**:
   - `TransientCardDetector`: Detects lower-third popup modals, subscribe bars, and title plates using low-resolution luma evidence, dual-pass proposal (flat plates + high-contrast closed text cards), gap-based aging, and timeline recurrence corroboration.
   - `PersistentOverlayDetector`: Detects watermarks, channel bugs, and burned overlays across shot transitions.
3. **Strict Legality & Degraded Fallback Semantics**:
   - High-confidence `FORBIDDEN` regions hard-exclude candidate positions across display intervals (including hold tails).
   - `BOTTOM_CENTER_SAFE` is never treated as universally legal or restored if hard-excluded.
   - If all candidates are hard-excluded, planners fall back to the deterministic least-bad candidate with explicit `degraded=True` and machine-readable `fallback_reason="all_candidates_forbidden_degraded"`.
4. **Dual-Tier QA Invariants**:
   - Authoritative analytical QA via exact polygon/interval intersection (`exact_forbidden_overlaps`).
   - Analytical 250 ms sampling (`forbidden_overlap_frames`) plus optional decoded-export sampling when a rendered video path is supplied.

---

## 2. Root Cause: Why Canny-Based Clutter Missed Flat Modals

The legacy visual analysis in `src/_1_understanding/vision.py` relied on Canny edge detection downsampled to an $8 \times 8$ grid (`clutter_map`).

While Canny edge detection identifies high-frequency texture (e.g., clothing folds, detailed backgrounds), it suffers from fundamental structural failure modes on broadcast overlays:
1. **Interior Flatness**: Programmed modal cards (such as YouTube subscribe banners, nameplates, lower thirds) are solid or semi-transparent plates with uniform color. The interior of the plate produces zero Canny edges.
2. **Boundary Sparsity**: The rectangular border of a card generates a single 1-pixel edge contour that vanishes or dilutes when averaged into an $8 \times 8$ downsampled grid.
3. **False Attractiveness**: Placement scoring actively seeks low-clutter zones. Because the solid card interior had zero edge energy, legacy placement planners treated the card as the *cleanest* background in the frame, aggressively placing subtitles directly on top of the modal.

Phase 0 resolves this by providing detectors with low-resolution grayscale/luma maps (`gray_map`) directly from the existing sampling pass, evaluating uniform plate fill, luminance contrast, boundary sharpness, and timeline persistence.

---

## 3. Architecture Data Flow

```text
Decoded Video Frames (existing 2.0 fps sampling pass)
    │
    ▼
FrameAnalysis.gray_map (64x36 downsampled luma, zero extra decode)
    │
    ├──► TransientCardDetector (flat plate + closed-contrast candidate proposal)
    └──► PersistentOverlayDetector (cross-shot temporal stability)
    │
    ▼
OccupancyDetectorRegistry
    │
    ▼
OccupancyTrack (immutable, sparse list of OccupancyRegion sorted by t_start)
    │
    ▼
Interval-Union Candidate Evaluation (evaluate_candidate / OccupancyEvaluation)
    │
    ▼
Layer 3 Placement Planning (PlacementPlanner / PodcastPlacementPlanner)
    │
    ├── Legal candidates scored and ranked (COSTLY penalized, FORBIDDEN filtered)
    └── If all forbidden → deterministic least-bad fallback (degraded=True)
    │
    ▼
Layer 4 Layout & Geometry Clamping
    │
    ▼
Layer 5 Renderer / Compositor
    │
    ▼
Layer QA Verification (exact interval intersection + 250 ms RenderQA)
```

---

## 4. Detectors Implemented

### A. TransientCardDetector (`transient_card.v1`)
- **Evidence Pass**: Runs on `FrameAnalysis.gray_map` over time.
- **Dual-Pass Proposal**:
  - *Pass 1 (Gradient Flatness)*: Identifies solid uniform banner plates with low internal gradient.
  - *Pass 2 (High-Contrast Morphological Closing)*: Identifies cards containing internal text or button icons by thresholding luminance deviation from local background followed by a $5 \times 5$ closing filter.
- **Temporal Tracking & Aging**: Groups contiguous frame candidates with $IoU \ge 0.50$. Tracks age out if inactive for $> 1.5\text{s}$ (`MAX_TRACK_GAP_SECONDS`), cleanly separating recurring discrete modal instances.
- **Timeline Recurrence Corroboration**: If identical card geometry ($IoU \ge 0.70$) recurs $\ge 3\text{s}$ apart, confidence is boosted by $+0.10$, confirming a programmed broadcast template and promoting confidence past the $\ge 0.80$ `FORBIDDEN` threshold.

### B. PersistentOverlayDetector (`persistent_overlay.v1`)
- **Evidence Pass**: Identifies static watermarks and corner logos persisting across multiple scene cuts.
- **Stability Analysis**: Tracks low temporal variance across shot boundaries; marks persistent corners as `FORBIDDEN` or `COSTLY` depending on duration and opacity.

---

## 5. Historical Detector and Isolated Placement Evidence

The results in this section were measured before canonical `run_pipeline()`
integration. They remain useful detector/subsystem and isolated-planner evidence,
but are not the production completion gate.

### Real Fixture: Smriti Mandhana Podcast Clip

Evaluated against the dedicated fixture [assets/inputs/smriti_mandhana_emotions_interview_clip.mp4](file:///d:/magic-hour-intern/assets/inputs/smriti_mandhana_emotions_interview_clip.mp4) (1886x1060, 22.98 fps, 59.79s) using transcript [outputs/day17/smriti_final/source_words.json](file:///d:/magic-hour-intern/outputs/day17/smriti_final/source_words.json).

### Detected Modal Occurrences:
| Event | Detected Interval | Confidence | Class | Geometry $[x_1, y_1, x_2, y_2]$ |
| :--- | :--- | :--- | :--- | :--- |
| **Modal #1** | **$12.74\text{s} - 15.85\text{s}$** | **$0.872$** | `FORBIDDEN` | $[0.331, 0.822, 0.662, 0.967]$ |
| **Modal #2** | **$37.39\text{s} - 40.55\text{s}$** | **$0.938$** | `FORBIDDEN` | $[0.319, 0.833, 0.681, 0.967]$ |

### Before vs. After Quantitative Collision Metrics:
| Pipeline Configuration | Exact Analytical Collisions | 250 ms RenderQA Collision Frames | Collision Rate |
| :--- | :--- | :--- | :--- |
| **Podcast Placement (Cut-Locked V2) — BEFORE** | 4 | 15 | 6.22% |
| **Podcast Placement (Cut-Locked V2) — AFTER** | **0 (-100%)** | **0 (-100%)** | **0.00%** |
| **Normal Fixed-Bottom Mode — BEFORE** | 7 | 28 | 11.62% |
| **Normal Fixed-Bottom Mode — AFTER** | **0 (-100%)** | **0 (-100%)** | **0.00%** |

### Selected Placements During Modal Interval ($12.74\text{s} - 15.85\text{s}$):
- **Caption #8 ($12.14\text{s} - 13.18\text{s}$)**: Steered from bottom-center ($y=860$) to **`RIGHT_MIDDLE` $(x=1075, y=500)$**.
- **Caption #9 ($13.18\text{s} - 14.08\text{s}$)**: Steered from bottom-center ($y=859$) to **`LEFT_MIDDLE` $(x=164, y=499)$**.
- **Caption #10 ($14.08\text{s} - 14.84\text{s}$)**: Steered from bottom-center ($y=860$) to **`LEFT_MIDDLE` $(x=170, y=500)$**.
- **Caption #11 ($14.84\text{s} - 16.76\text{s}$)**: Steered from bottom-center ($y=859$) to **`LEFT_MIDDLE` $(x=168, y=499)$**.

### Visual Decoded Frame Inspection:
Inspected frames at $t = 14.00\text{s}$, $14.25\text{s}$, $38.25\text{s}$, and $40.50\text{s}$ via side-by-side contact sheet:
- Before: Captions directly cover the white "Raj Shamani SUBSCRIBE" card.
- After: Captions sit cleanly in `LEFT_MIDDLE` and `RIGHT_MIDDLE`, leaving the modal card 100% visible and unoccluded.
- Invariant confirmed: **The founder-visible modal collision is completely absent in real output.**

---

## 6. Canonical Production Integration Verification

`scripts/verify_production_occupancy_pipeline.py` ran the real canonical
`run_pipeline()` path twice on
`assets/inputs/smriti_mandhana_emotions_interview_clip.mp4`. Both arms cleared
the in-memory vision cache before execution. The script retained the immutable
`OccupancyTrack` in `PipelineDiagnostics`, computed exact overlap records from
`placement_plans`, and decoded each rendered MP4 at 250 ms QA samples.

### Detector Output

Both cold-cache arms produced the same four high-confidence transient modal
regions: `12.453–16.004s`, `12.453–12.885s`, `16.169–16.335s`, and
`36.903–40.554s`. This is current production evidence and is intentionally kept
separate from the earlier isolated detector intervals above.

### CREATIVE / Podcast Arm

- 8 occupancy-affected captions and 8 measured hard-excluded candidate evaluations.
- 0 degraded fallbacks.
- Exact forbidden overlap records: 0.
- Occupancy collision rate: 0.00%.
- Decoded 250 ms RenderQA forbidden-overlap frames: 0.
- No top/upper anchors.
- Valid 1886×1060 MP4, 59.83s, with audio preserved.
- Total pipeline time: 251.214s; vision analysis: 77.782s; occupancy detection: 1.386s; vision cache hit: false.

### NORMAL Arm

- 7 occupancy-affected captions, 7 measured hard-excluded candidate evaluations, and 7 `normal_mode_forbidden_escape` transitions.
- All unaffected captions remained `bottom-center-safe`; every escape used `middle-center-safe`.
- Body-only typography remained active (`editorial_word_limit = 0`, all rendered words `PRIMARY`); creative routing remained inactive.
- 0 degraded fallbacks.
- Exact forbidden overlap records: 0.
- Occupancy collision rate: 0.00%.
- Decoded 250 ms RenderQA forbidden-overlap frames: 0.
- No top/upper anchors.
- Valid 1886×1060 MP4, 59.83s, with audio preserved.
- Total pipeline time: 211.892s; vision analysis: 73.014s; occupancy detection: 1.622s; vision cache hit: false.

The historical fixed-NORMAL path did not run visual analysis, so an exact
same-checkout incremental baseline is not reproducible without disabling the
new production contract. The measured cold NORMAL vision cost (73.014s on this
machine) is therefore recorded as a Phase 1 optimization target. Occupancy
itself reused sampled `FrameAnalysis.gray_map`, performed no extra video decode,
loaded no model, and added 1.622s.

The existing three-arm `scripts/verify_production_exports.py` regression also
passed: NORMAL portrait (63.24s), CREATIVE portrait (32.84s), and CREATIVE
landscape (87.36s).

## 7. Test Suite Results

- **Focused occupancy, subtitle-mode, podcast, and placement suites**:
  - **142 passed, 8 subtests passed in 7.24s**.
- **Affected pipeline integration suites**:
  - **91 passed, 42 subtests passed in 18.97s**.
- **Full Repository Regression Suite**:
  - **1370 passed, 0 failures, 161 subtests passed in 34.13s** (2 existing Pillow deprecation warnings). The earlier Day 17 baseline was 1361 passed and is not reused as completion evidence.

---

## 8. Production Impact & Compatibility

1. **No-Op Preservation**: When no occupancy regions are detected (or `OccupancyTrack` is empty), placement planning behavior and candidate scores are identical to baseline.
2. **Zero Extra Decode Overhead**: `gray_map` is extracted by downsampling the Pillow frames already decoded during the existing 2.0 fps analysis pass. Zero additional video decodes were introduced.
3. **No Heavy ML Dependencies**: Detection is pure signal processing on downsampled luma arrays (numpy-based). No deep learning inference, GPU requirement, or external model download was added.
4. **No Artificial Duration Caps**: The track handles arbitrary video lengths efficiently because regions are stored sparsely per event ($O(N_{\text{events}})$ memory, typically $< 10$ objects per minute).

---

## 9. Status & Next Architectural Phase

### **Status: `PHASE 0 — PRODUCTION COMPLETE`**

### Phase Status and Next Step:

- **Phase 0 — production complete.**
- **Phase 1A — persistent Layer 1 analysis cache complete.**
- **Phase 1B — minimal `AnalysisBundle` contract complete.**
- `CreativeContext`, `CreativePlan`, `LayoutPlan`, affect, speaker tracking, and related creative architecture remain deferred.
