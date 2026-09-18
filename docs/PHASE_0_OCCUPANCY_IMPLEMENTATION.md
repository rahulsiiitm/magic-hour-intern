# Phase 0 Implementation Report: OccupancyTrack & Modal Collision Avoidance

**Authoritative Architecture Target:** `EMOTION_AND_PLACEMENT_REWIRE.md`  
**Status:** **`PHASE 0 — COMPLETE`**  
**Date:** September 18, 2026 (Day 17 Closeout)

---

## 1. Summary

Phase 0 introduces the **`OccupancyTrack`** subsystem — the first architectural vertical slice defined in `EMOTION_AND_PLACEMENT_REWIRE.md`. Its purpose is to provide sparse, time-bounded visual occupancy evidence to Layer 3 placement planners, making modal and persistent overlay collisions structurally avoidable.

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
   - Visual RenderQA verification via 250 ms decoded-frame sampling (`forbidden_overlap_frames`).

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

## 5. Real Fixture Evidence: Smriti Mandhana Podcast Clip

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

## 6. Test Suite Results

- **OccupancyTrack Unit & Integration Suite**:
  - `tests/test_occupancy_track.py`: **56 passed in 0.49s**
- **Placement & Podcast Suites**:
  - `tests/test_occupancy_track.py` + `tests/test_podcast_placement.py` + `tests/test_phase3_placement.py` + `tests/test_placement_policy.py` + `tests/test_placement_preferences.py` + `tests/test_adaptive_placement.py`: **120 passed in 5.98s**
- **Full Repository Regression Suite**:
  - Total: **1361 passed, 0 failures, 161 subtests passed in 33.55s** (2 existing Pillow deprecation warnings from legacy tests).

---

## 7. Production Impact & Compatibility

1. **No-Op Preservation**: When no occupancy regions are detected (or `OccupancyTrack` is empty), placement planning behavior and candidate scores are identical to baseline.
2. **Zero Extra Decode Overhead**: `gray_map` is extracted by downsampling the Pillow frames already decoded during the existing 2.0 fps analysis pass. Zero additional video decodes were introduced.
3. **No Heavy ML Dependencies**: Detection is pure signal processing on downsampled luma arrays (numpy-based). No deep learning inference, GPU requirement, or external model download was added.
4. **No Artificial Duration Caps**: The track handles arbitrary video lengths efficiently because regions are stored sparsely per event ($O(N_{\text{events}})$ memory, typically $< 10$ objects per minute).

---

## 8. Status & Next Architectural Phase

### **Status: `PHASE 0 — COMPLETE`**

### Next Phase (Deliberately Deferred to Phase 1):
Per `EMOTION_AND_PLACEMENT_REWIRE.md`:
- **Phase 1**:
  - `AnalysisManifest` and content-addressed analysis caching.
  - `AnalysisBundle` unifying Layer 1 signals.
  - Initial `CreativeContext`, `CreativePlan`, and `LayoutPlan` contract foundations.
- *(Do NOT implement until Phase 1 kickoff).*
