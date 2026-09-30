# Documentation index

This index distinguishes current implementation guidance from dated evidence
and proposals. Source code and tests remain authoritative when an older report
conflicts with current behavior.

## Current architecture and behavior

- [System architecture](SYSTEM_ARCHITECTURE.md) — runtime flow, Layer 0–5
  responsibilities, and production contracts.
- [Creative engine architecture](CREATIVE_ENGINE_ARCHITECTURE.md) — implemented
  creative capabilities and the longer-term policy/design-system direction.
- [Spatiotemporal placement](SPATIOTEMPORAL_PLACEMENT_ARCHITECTURE.md) — current
  opt-in engine, migration status, constraints, and acceptance work.
- [Subject-aware palettes](subject-aware-palettes.md) — evidence-based accent
  choice, authority order, emphasis weight, fallbacks, and limitations.
- [Local creative planning](creative-planning/README.md) — model providers,
  configuration, validation, replay, and fallback behavior.
- [Caption style modes](CAPTION_STYLE_MODES.md) — renderer/layout mode names and
  compatibility identifiers.
- [Font library](FONT_LIBRARY.md) — bundled font catalog and regeneration tools.

## Implemented subsystem notes and evaluations

These records explain specific implementations or contain dated measurements;
their test counts and evaluation outcomes are snapshots, not live status.

- [Phase 0 occupancy implementation](PHASE_0_OCCUPANCY_IMPLEMENTATION.md)
- [Phase 1A analysis cache](PHASE_1A_ANALYSIS_CACHE.md)
- [Phase 1B analysis bundle](PHASE_1B_ANALYSIS_BUNDLE.md)
- [Day 17 design-system evaluation](DAY17_DESIGN_SYSTEM_EVALUATION.md) —
  evaluation-only; needs more tuning.
- [Podcast short-form policy](podcast-short-form/README.md)
- [Podcast placement V1 evaluation](podcast-placement-v1.md) — historical
  experiment and results; see its status note before applying it to production.
- [Caption design refinement](caption-design-refinement.md) — concise design
  decisions and existing motion behavior.
- [Codebase audit](../CODEBASE_AUDIT.md) — dated audit snapshot, not a live
  inventory or current test count.

## Proposals and benchmarks

- [Spatiotemporal placement proposal](proposals/PROPOSAL_1_SPATIOTEMPORAL_CAPTION_PLACEMENT.md)
  is a proposal, not the implementation contract.
- [Benchmark documentation](../benchmarks/README.md) — benchmark inputs,
  methods, and historical results.

Benchmark and phase reports are retained as evidence. Do not treat their old
roadmaps, counts, or “next step” sections as current without checking the source
and the current architecture pages above.
