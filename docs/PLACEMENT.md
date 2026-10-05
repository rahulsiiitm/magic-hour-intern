# Placement contracts and acceptance status

`legacy` is the production default; `spatiotemporal` is pending cross-video
acceptance. Both are Layer 3 implementations selected by
`PipelineConfig.placement_engine`, within the common production pipeline.

NORMAL defaults to `BOTTOM_CENTER_SAFE`; top/upper requests resolve there.
Only high-confidence forbidden occupancy over the actual display interval permits
the deterministic escape to `MIDDLE_CENTER_SAFE`. If both are forbidden, choose
the deterministic least-bad candidate and record degradation.

CREATIVE vocabulary belongs to the template/policy. Ordinary portrait candidates
are bottom-center-safe and middle-center-safe. Redline additionally permits
measured face-left/right pockets in portrait and landscape, using local detected
face evidence. A safe face-side reading zone persists across small orientation
changes. A scene cut, subject-center displacement greater than 12% in normalized
frame coordinates, or a face-size ratio greater than 1.3 releases the old side;
containment and occupancy can release it
at any block boundary. This retention is opt-in for Redline only. Placement uses
facing-side space first. A Redline HERO whose facing pocket would destroy its
minimum display hierarchy can try the opposite existing face-side pocket, then
ordinary safe fallback; no face/occupancy/containment gate is relaxed. Placement uses
face direction and the existing safety/occupancy gates. Redline uses the existing
30% general body-overlap budget for
foreground face-asides instead of the dynamic style's 12% budget; padded face
intersection still rejects a candidate outright. Direction comes from existing
YuNet landmarks retained in analysis-cache version `vision-analyzer.v3`; fallback
upper-person boxes do not claim a facing direction. Other templates retain their
candidate vocabulary. Layer 3 interprets faces, subjects,
clutter and occupancy, scores candidates and chooses anchors. Layer 4 owns text
measurement, wrapping, fitting, non-clipping bounds and configured safe margins.

`placement/placement.py` and `podcast_placement.py` own default and active
speaker/stability policies. Podcast content uses the common pipeline without a
separate renderer. `engine.py`, `candidates.py`, `constraints.py`, `scoring.py`,
`scene.py` and `temporal.py` implement measured spatiotemporal selection.
`compatibility.py` certifies fallback interoperability; uncertified failures
cannot silently replace a plan. Layer 1 occupancy supplies independent evidence.

One continuously visible block owns one base anchor/X/Y across its display
segment. Word opacity/scale/reveal cannot move that base. Preserve position through
cuts during speech; `layout/temporal.py` trims silent post-speech hold at cuts.
Approved placement and cut decisions are sealed into CreativePlan.

Promotion requires all dedicated clips, portrait/landscape stability, face/subject
safety, legal containment, useful negative-space selection and certified fallback.
The greedy/temporal selector diagnostic distinction remains pending acceptance.
Keep placement regression tests and diagnostics during this deferred migration.

The cleanup comparison on dedicated ASUS portrait and Tom Holland landscape
clips validated repeatability and exports. ASUS recorded one forbidden collision
for each spatiotemporal selector versus zero for legacy; Tom Holland recorded zero
for all three. This is evidence against deleting the current default. Full metrics
are generated locally under `benchmarks/generated/placement-cleanup/`.
