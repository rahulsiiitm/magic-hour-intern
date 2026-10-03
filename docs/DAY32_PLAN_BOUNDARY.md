# Day 32: canonical production execution boundary

## Locked product scope

Manual offers exactly six existing dynamic launch templates; template design and
polish belong to Stage 2.5. Auto is an independent coherent caption designer, not
a template selector. Stage 3 is not implemented here. The existing non-template
creative route remains available and carries no manual template ID or revision.

## Boundary

Speech/analysis plus manual template or existing bounded creative decisions
-> draft CreativePlan -> provisional Layer 4 layout -> deterministic palette,
readability, containment, cut and occlusion resolution -> finalize_creative_plan
-> FINAL CreativePlan -> approved Layer 4 execution -> existing compositor
-> staged MP4 validation -> atomic publication.

Drafts and finals use the same CreativePlan type. Finalization is explicit and
one-way; a finalized plan cannot be finalized again. Execution data is sealed in
immutable canonical JSON bytes. Accessors decode detached copies. A fingerprint
protects mutable legacy intent/provenance descendants against post-approval
changes. No adaptation runs after this boundary.

The execution extension records resolved style/layout/composition, video metadata,
template ID/revision for Manual, source SHA-256, approved rendered-word states,
per-state support, normalized timing, cut-trim decisions, safety/containment
records and compositor settings. Behind-subject replay retains only required
sampled masks and occlusion decisions. Model request logs and acoustic inference
objects are not part of execution data.

Layer 4 remains measurement authority. Provisional coordinates are never AI
output. Late font/weight changes are measured before final approval, and final
support footprints receive a shared caption-level fit/translation. Reveal states
retain one stable base position. Approved geometry is persisted for exact replay;
replay does not reflow or creatively reinterpret it.

## Persistence and replay

Production writes <output-stem>.creative-plan.json. Replay accepts that artifact
through render_from_creative_plan or PipelineConfig.creative_plan, detected before
model loading, transcription, alignment or creative analysis. Initial export and
replay share compose_creative_plan, then the existing SubtitleRenderer/compositor.

Sources must match full SHA-256 byte identity and saved execution metadata.
Bundled font references are portable registry keys with content hashes. Saved
style/layout/cut decisions reject replay overrides. Legacy v1 plans without an
execution extension remain readable and use the historical duration/layout
compatibility route; they do not offer the new exact production replay guarantee.

The final contract is independent of mutable template catalog values. Its saved
revision records the design used to compile it; replay consumes resolved values.

## Success and exclusions

Both no-caption copying and caption rendering validate the staged MP4 with the
existing validator before replacing the output. Resolution, duration, container
and required source audio must pass. A failed validation cannot replace an earlier
successful output. Approved behind-subject failures fail instead of switching
render modes after finalization. This checks the existing validator's criteria, not a new codec
or frame-quality benchmark.

No ASR/alignment change, new font, template variety, deployment/API infrastructure,
active-speaker work or spatiotemporal research was added. Evaluation-only design
systems and legacy non-dynamic styles retain their compatibility paths.

Next: explicitly authorize Stage 2.5 design/polish of the six launch templates.

## Resolved group decorations

Compiled rows may explicitly group source indices into visual zones, reserve a
measured gap, and request one thin divider after a row. Every source word must
still occur exactly once, with its original speech clock; only display ordering
may differ. Display casing and block-onset group reveal are resolved properties.
Layer 4 measures the complete group, resolves divider endpoints/thickness/color,
and includes the line in shared containment transforms before finalization.
Approved SubtitleState.decoration_lines carry ResolvedDecorationLine values.
Layer 5 draws those values without layout or design decisions. Historical states
default to no decorations. An optional bounded composition width overrides the
ordinary compact landscape width only for explicitly authored wide groups.
