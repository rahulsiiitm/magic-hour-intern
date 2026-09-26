# Phase 1B — Minimal AnalysisBundle V1

**Status:** `PHASE 1B — MINIMAL ANALYSIS BUNDLE COMPLETE`

Phase 1A added persistent, content-addressed replay for `FrameAnalysis`.
Phase 1B establishes a minimal immutable Layer 1 evidence contract containing:

- the exact `frame_manifest` used by `VisionAnalyzer`;
- the replayed or computed `frame_analysis` tuple;
- the derived `occupancy_track`;
- deterministic occupancy detector `(id, version)` provenance.

`build_analysis_bundle()` performs the existing production sequence once: vision
analysis or cache replay, followed by occupancy detection over those same frames.
It does not decode video, run inference, or hash the source a second time.
Occupancy remains cheap derived evidence and is not persisted in Phase 1B.

Cache observations, timings, and device identity remain outside the evidence
bundle in `AnalysisBuildResult` and existing pipeline diagnostics.

The broader future bundle remains deferred; the current placement authority is
`SPATIOTEMPORAL_PLACEMENT_ARCHITECTURE.md`.
Phase 1B does not add speech, transcript, content-style, affect, speaker, shot,
person, face, camera, color, audio-scene, creative, layout, or typography data.
