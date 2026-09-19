# Phase 1A — Persistent Layer 1 Analysis Cache

**Status:** PHASE 1A — ANALYSIS CACHE COMPLETE  
**Scope:** Replay of the existing `FrameAnalysis[]` only. This does not add an
`AnalysisBundle`, creative planning model, speaker tracking, or renderer change.

## Ownership and runtime flow

`src/_1_understanding/analysis_cache.py` owns the persistent cache. The
production flow is:

```text
Video + VisionConfig + detector/model identities
        ↓
AnalysisManifest (canonical JSON → SHA-256 key)
        ↓
memory LRU → persistent NPZ → VisionAnalyzer on miss
        ↓
FrameAnalysis[]
        ↓
OccupancyTrack / placement / optional occlusion
```

`pipeline.py` only orchestrates the analyzer and publishes diagnostics. Layer 3,
Layer 4, and Layer 5 do not own or populate analysis cache state.

## Manifest and cache identity

`AnalysisManifest` is immutable and contains:

- manifest and NPZ format versions;
- full source-file SHA-256 and byte size;
- probed width, height, duration, and source FPS;
- analysis FPS, analysis/map resolution, detection confidence, dilation,
  scene-cut threshold, foreground/product class sets, area thresholds, and face
  detection thresholds/margins;
- explicit VisionAnalyzer algorithm version;
- NumPy, OpenCV, and Ultralytics versions;
- SHA-256 identities for locally available segmentation and face weights, or an
  inspectable model reference when a weight file is not local.

Device selection, placement hysteresis, typography, styling, subtitle mode, and
render configuration are excluded because they do not change Layer 1 evidence.
The key is SHA-256 over sorted, whitespace-free canonical JSON.

The source is fully hashed on each lookup. This favors correct invalidation over
stat-only shortcuts. The production benchmark below includes this hashing cost
and still retains a 1.52x total speedup; very large media may justify a separately
validated fingerprint index later.

## Replay format and invalidation

Artifacts live under `.cache/vision_analyses/` as:

- `<key>.json`: human-readable manifest;
- `<key>.npz`: compressed arrays plus JSON frame metadata, loaded with
  `allow_pickle=False`.

Replay preserves timestamps, frame indices, scene cuts, person/foreground/
clutter/motion/face/product/gray maps, confidences, evidence types, and face and
product boxes. Writes use a same-directory temporary file followed by atomic
replacement.

A missing artifact, manifest/schema/format mismatch, missing map, invalid map
shape, or unreadable NPZ is a cache miss. Corrupt/incompatible files are removed,
vision is recomputed, and the exact key is replaced. Cache read/write failures do
not make the production pipeline fail.

## Diagnostics

`PipelineDiagnostics.analysis_cache` reports the schema version, key, hit, path,
load/write time, invalidation reason, frame count, and memory/persistent/computed
source. Existing occupancy diagnostics retain `vision_analysis_seconds` for
compatibility and also expose unambiguous `vision_compute_seconds`,
`analysis_cache_load_seconds`, `analysis_cache_write_seconds`, and
`occupancy_detection_seconds`.

## Measured production benchmark

Fixture: `assets/inputs/tom_holland_production_test_12s.mp4`, NORMAL production
pipeline, 12.13 seconds, 88 cached frames. Cold and warm measurements used fresh
Python processes; warm replay therefore did not rely on the process-local LRU.

| Metric | Cold | Warm |
| --- | ---: | ---: |
| Vision compute | 10.5069 s | 0.0000 s |
| Cache write/load | 0.2267 s write | 0.0873 s load |
| Occupancy detection | 0.1200 s | 0.1651 s |
| Total pipeline | 41.9517 s | 27.5514 s |

Total speedup was **1.52×**, saving **14.40 seconds**. The compressed cache was
1,555,530 bytes, or approximately 17,676 bytes per sampled frame.

Cold and persistent warm runs produced the same occupancy regions, placement
anchors and geometry, safety decisions, zero exact forbidden overlaps, and zero
top/upper placements. Both rendered MP4s passed dimension, duration, and audio
validation.

## Known limitations

- Cache storage is local and currently has no disk quota or automatic eviction.
- A full source SHA-256 is computed per lookup; this is robust but may become
  measurable for multi-gigabyte sources.
- Algorithm changes require intentionally bumping `VISION_ANALYZER_VERSION`.
- This cache covers visual `FrameAnalysis` only; transcription, alignment,
  creative planning, layout, and rendering still run normally.
- Legacy evaluation-only `.pkl` files are neither trusted nor read by production.
