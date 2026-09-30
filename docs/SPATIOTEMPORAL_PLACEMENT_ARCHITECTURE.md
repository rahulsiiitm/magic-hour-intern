# Scene-aware spatiotemporal placement migration

Status: Stage F controlled opt-in pipeline integration implemented; validation in progress.
Status reviewed: 2026-09-30. Earlier implementation notes below retain their
original dated context; verify current behavior against source and tests.
This document defines the spatiotemporal placement architecture and migration status.
`placement_engine="legacy"` remains the production default.
`placement_engine="spatiotemporal"` is an explicit opt-in evaluation and migration route.
Existing production contracts remain in force.

## 1. Decision and boundaries

Introduce a generic, deterministic placement engine incrementally, behind an
evaluation boundary. Reuse AnalysisManifest, its content-addressed cache,
AnalysisBundle, OccupancyTrack, CanonicalSpeechPlan, and CreativeContext.
Genres can influence bounded creative objectives, never select geometric solvers.

Layer 1 supplies factual evidence; Layer 2 owns speech and timing; Layer 3 owns
intent, visual constraints and trajectory selection; Layer 4 owns measurement,
fitting and exact geometry; Layer 5 renders. Layer numbers are ownership
boundaries, not a required execution order.

The engine receives candidates measured through Layer 4 before evaluating their
visual safety. It cannot score one rectangle and render another. Final fitting,
margin adjustment or animation-envelope changes require validation of the final
rectangle before rendering. This is a dependency handshake, not a second renderer.

## 2. Current subsystem matrix

Source paths are relative to the repository root. General =
`src/_3_creative/placement/placement.py`; policy = `placement_policy.py` in the
same directory; podcast = `podcast_placement.py` in that directory.

| Concern | PlacementPlanner | PlacementPolicyEngine / orchestrator | PodcastPlacementPlanner |
|---|---|---|---|
| Candidate generation | Eight legacy rectangles; production removes top and adds middle-center; adaptive grid disabled in production | Four landscape anchors; two portrait anchors | Legacy/V1/V1.1 four anchors; V2 nine relational/seed anchors |
| Coordinates | Measured pixel rectangle, clamped dimensions | Fixed normalized zones for safety/scoring, then separately resolved measured pixels | Measured pixels; V1 metrics preserve actual width rather than scoring truncated text; V2 speaker-relative coordinates |
| Face protection | Derived upper-person proxy, default 75th percentile | Maximum face map, upper-person fallback; rejection above .20 zone occupancy | V1.1 peak head proxy > .05; V2 face/eye/mouth geometry and clearance |
| Person protection | .30 default threshold, .03 tie tolerance; configurable by style | .40 hard threshold, editorial torso exceptions | Median overlap > .15 unsafe; high-confidence evidence needed to escape uncertainty |
| Product protection | Foreground-minus-person proxy, .35 safety threshold | Product map penalty 1.5; hard overlap > .65 when product area >= .20 under SUBJECT_OPPOSING | Foreground penalty in V1.1; no independent product protection contract |
| Clutter / motion | Explicit penalties .20 / .10; unsafe thresholds .65 / .60 | Mean clutter/motion; clutter .65 hard cutoff; anchor-dependent clutter weight .85 or .40, motion .20 | V1.1 mainly body/head/foreground/clearance; V2 expands relationship and visual metrics |
| Occupancy | Shared evaluator BEFORE scoring; soft cost subtracted | Orchestrator checks measured rectangles AFTER policy decision; legal alternatives ordered by policy, not joint cost | Post-selection check; legal alternatives ranked by occupancy cost + 2x person overlap |
| Hard vs soft | Occupancy hard; head/body eligibility relaxes to least-overlap if none safe | Explicit safety filter, but LOW/default path bypasses it | Unsafe eligibility with least-risk fallback; occupancy separately enforced |
| Fallback | All-forbidden severity + stable name, degraded; no analyses returns no plans | All visual candidates fail: bottom fallback; all occupancy candidates fail: shared severity, degraded | Missing/uncertain evidence bottom or recent safe state; all occupancy forbidden: shared severity, degraded |
| Cuts | Reconsiders anchor; production does not split visible blocks | Any cut in aggregated interval relaxes threshold | Legacy shot locking; V1.1 shot bookkeeping and bounded borrowing; V2 resets speaker state |
| Hysteresis | .08 default, preference may relax by .025; movement penalty .14 | .20 continuity bonus AND >.20 switch threshold; cut relaxation .10 | V1.1 3-second hold and .20 cost improvement; V2 1.2-second hold |
| Shot locking | Persistent anchor, released by cut/unsafe evidence | Previous decision, no implemented minimum-hold counter despite config field | Explicit legacy cut lock; V1.1 is hold/uncertainty state, not an unconditional shot lock |
| Speaker | No identity | Dominant visual subject, not active speaker | V2 mouth-region motion and left/right heuristic; not a tracked audiovisual identity |
| Portrait | Bottom preference; production candidate generator still includes side candidates | Explicit bottom/middle whitelist | Four-anchor V1.1 vocabulary is not explicitly portrait-filtered |
| Landscape | Scene-aware candidate selection | Side anchors and category preferences | Side/center gaps and speaker-adjacent coordinates |
| NORMAL | Separate plan_normal_mode_placements function | Bypassed by production NORMAL route | NORMAL reuses only compute_placement_coordinates |
| Production status | General production fallback | Opt-in layer3_placement route | V1.1 is production for V3 podcast route despite evaluation-only module docstring; V2 opt-in evaluation/scripts |

### Duplicated mechanisms and best reusable implementations

| Mechanism | Existing duplication / strongest source | Migration action |
|---|---|---|
| Map rectangle sampling | General region_score and podcast measure_region_occupancy are almost identical; policy uses different rounding | Extract only after byte-for-byte fixture comparison; preserve legacy rounding wrappers |
| Evidence sampling/reduction | General percentile, policy max/mean, podcast median/peak and bounded borrowing | Reuse policy aggregation structure and podcast freshness semantics; keep reduction mode explicit, not silently unified |
| Occupancy legality | Already shared in _1_understanding/occupancy/track.py | Call evaluate_candidate directly; retain confidence tiers and candidate_overlap_severity |
| Occupancy orchestration | Three adapters repeat normalization, evaluation and fallback | Extract later with legacy ranking options; do not change old order/cost semantics during extraction |
| Geometry | General seeds, policy resolver, podcast coordinates, L4 geometry constants | Layer 4 measurement/final visual bbox is authority; preserve old seed coordinates through adapters |
| Temporal state | General anchor persistence, policy continuity, podcast hold/staleness | Podcast V1.1 is strongest uncertainty baseline; retain all existing selectors as comparison arms |
| Relational candidates | Podcast V2 and V1.1 long-form adjacency | Extract geometry relationships, remove category gate only in new evaluation engine |
| Exact occupancy QA | src/qa/metrics.py | Reuse exact interval overlap; distinguish planner rectangle from actual ink/animation envelope |
| Display lifetime | display_intervals.py used by NORMAL, policy and podcast; general computes its own | Reuse canonical helper; characterize general differences before changing it |

Thresholds above are NOT interchangeable. They use different rectangles,
evidence reductions and score directions (quality maximized versus cost
minimized). Averaging them would change behavior without evidence.

### Concrete audit hazards

1. Policy `resolve_anchor_to_placement` has no MIDDLE_CENTER_SAFE branch:
   a selected middle anchor resolves to bottom-center-safe. Existing anchor tests
   do not establish end-to-end middle geometry correctness for this resolver.
2. Policy safety zones differ from measured output rectangles. Caption width
   only incurs a side-anchor scoring penalty; it does not change the safety zone.
3. General and podcast candidate vocabularies do not uniformly enforce the
   documented portrait restriction. Prefix-based safety is inconsistent across
   core contracts, uppercase podcast names and Layer 4 constants.
4. Policy LOW/default fallback bypasses visual filtering; all-visual-rejected
   fallback can restore bottom. Occupancy later checks it, but does not prove
   face safety. Degraded currently primarily describes occupancy failure.
5. `_enforce_bottom_safe_margin` adjusts placements after occupancy checks.
   An earlier legality result cannot prove that the adjusted rectangle is legal.
6. General visual sampling is mainly speech-local whereas occupancy covers the
   computed display hold. Policy can borrow an unbounded nearest sample; podcast
   V1.1 bounds borrowing to .5 seconds and recent safe evidence to 2 seconds.
7. Frozen FrameAnalysis/AnalysisBundle do not make nested NumPy buffers deeply
   immutable. New contracts must not claim otherwise or mutate shared evidence.
8. `min_hold_captions` is declared in policy config but unused by its decision path.
9. Analysis and pipeline exception boundaries can fall back to empty occupancy
   or fixed placement. Missing evidence must be reported as unknown, not safe.

These are code-audit findings, not newly demonstrated production incidents.
Do not silently repair them while claiming a behavior-preserving extraction.

## 3. Actual production flow and selection sites

`src/pipeline.py:run_pipeline` resolves manual/category/style configuration first.
NORMAL forces conventional style and suppresses creative routing. Short-editorial
and explicit DesignSystem evaluation have separate branches.

For plans requiring visual placement, outside those bypasses:

1. build_analysis_bundle builds/replays one set of FrameAnalysis records and runs
   occupancy detectors on those existing samples.
2. NORMAL -> plan_normal_mode_placements.
3. Otherwise V3 with resolved podcast_format -> PodcastPlacementPlanner with
   enable_v1_1=True; long-form enables speaker-adjacent geometry.
4. Otherwise layer3_placement -> plan_layer3_placements -> PlacementPolicyEngine.
5. Otherwise -> PlacementPlanner(production=True, adaptive=False).
6. Portrait/V3 final bottom-margin adjustment may alter selected geometry.
7. LayoutEngine.build_dynamic_states consumes PlacementPlans, or builds fixed
   states when plans are absent. Optional contextual AI/replay planning can then
   replace states/placements. Cut-tail trimming preserves speech.
8. OcclusionPlanner runs AFTER placement/state resolution. Existing renderer
   executes SubtitleState words and positions, then the export path handles audio.

Full object path: Word -> Caption -> CaptionPlan -> measured candidate / decision
-> PlacementPlan -> LayoutEngine -> SubtitleState -> existing Layer 5 renderer.
CanonicalSpeechPlan remains the speech reference; no new caption timeline.

Other selection implementations that must be included in a future migration:

- `src/core/design_system_execution.py:execute_design_system` calls Layer 4
  compile_beat_layout and Layer 3 design_systems/resolver.py:select_placement.
  This is explicit evaluation; it has its own policy vocabulary, including upper
  regions. Its candidates must not leak into new production candidate generation.
- `src/_3_creative/planning/creative_planning/runtime.py:run_contextual_planning`
  and rendering.py can replace placements for AI/replayed plans.
- Short-editorial state construction bypasses these three planners.
- `src/_3_creative/placement/placement_policy.py` is the canonical policy module,
  not a fourth solver.
- Evaluation callers: evaluate_spatiotemporal_placement.py,
  evaluate_visual_analysis_accuracy.py, evaluate_podcast_placement.py,
  evaluate_podcast_placement_v2.py, evaluate_podcast_speech.py,
  podcast_stability_evaluation.py, verify_smriti_occupancy.py,
  generate_v2_visual_previews.py and render_podcast_v2_video.py.
  They select engines independently; they do not establish production authority.

## 4. External research and its limits

Checked public documentation on 2026-09-21. These observations do not establish
proprietary algorithms, numerical thresholds or collision guarantees.

| Source | Publicly documented behavior | Engineering inference for this repository |
|---|---|---|
| [OpusClip layouts](https://help.opus.pro/docs/article/apply-the-layouts) | Clip and individual scene layouts can be changed; templates set defaults | Retain explicit override scope and scene-level diagnostics |
| [Riverside Smart layouts](https://support.riverside.fm/hc/en-us/articles/5500983027101-Apply-Smart-layouts-to-your-video) | Speaker-oriented scenes; screen shares/presentations can become primary; generated scenes remain editable | Semantic importance includes shared content, not only faces |
| [Descript Automatic Multicam](https://www.descript.com/blog/article/descript-season-7-rooms-zoom-automatic-multicam) | Speaker changes select scenes; rapid dialogue can use a multicam layout | Switching needs sequence context, not instantaneous speaker detection |
| [Adobe Auto Reframe](https://helpx.adobe.com/premiere/desktop/add-video-effects/commonly-used-effects/add-auto-reframe-effect-to-a-clip.html) | Motion settings change tracking/keyframe density; generated path can be overridden | Expose movement tolerance independently of semantic targets |
| [CapCut Auto Reframe](https://www.capcut.com/tools/auto-reframe) | Public product description offers subject/movement tracking for reframing | Subject association is evidence; reframing does not establish subtitle avoidance |
| [Captions positioning](https://help.captions.ai/docs/captions/move-and-resize) | Project-wide caption location, rotation and size editing | Manual scope and reproducible overrides matter |
| [VEED subtitle controls](https://support.veed.io/en/articles/11172739-how-to-add-subtitles-to-your-video-automatically) | Moving one subtitle box normally moves the others | Stable global placement is a valid intentional product behavior |
| [Vizard speaker identification](https://vizard.ai/blog/vizards-speaker-identification-just-got-smarter) | Describes speaker tracking driving layout changes | Association confidence and layout continuity need separate diagnostics; claimed accuracy is not independently verified here |
| [Submagic caption positioning](https://care.submagic.co/en/article/how-to-move-the-position-of-captions-1j14ohm/) | Documents manual subtitle positioning controls | Preserve editor corrections as explicit overrides and potential future preference labels |

None of these sources establishes a subtitle collision-avoidance guarantee or
the use of a particular temporal solver. No such claim is used in this design.

Research foundations:

- [Hu et al., Speaker-Following Video Subtitles (2014)](https://arxiv.org/abs/1407.5145)
  combines audiovisual speaker identification with global subtitle placement
  optimization. This supports separating association evidence from sequence
  selection; its usability result is not proof for our fonts, clips or audience.
- [Tapu et al., Dynamic Subtitles (2019)](https://openaccess.thecvf.com/content_ICCVW_2019/papers/ACVR/Tapu_Dynamic_Subtitles_A_Multimodal_Video_Accessibility_Enhancement_Dedicated_to_Deaf_ICCVW_2019_paper.pdf)
  describes detection, tracking, recognition, active-speaker analysis, temporal
  segmentation and subtitle positioning as separable steps. We reuse the
  separation, not its model stack or unverified accuracy claims.
- [Akahori et al., ROI and speaker-aware placement](https://waseda.elsevierpure.com/en/publications/dynamic-subtitle-placement-considering-the-region-of-interest-and/)
  uses viewer eye-tracking to place subtitles near, without covering, important
  regions. Proximity and interference are distinct objectives; we have no such
  eye-tracking data and must not equate low clutter with low importance.
- [Automatic Generation of Visual-Textual Presentation Layout](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/TOMM-2014-0143.pdf)
  combines saliency, gaze, face and text information with layout optimization.
  Useful lesson: separate importance features from geometric feasibility.
  Static presentation layouts do not prove temporal subtitle performance.
- [LayoutPrompter (2023)](https://arxiv.org/abs/2311.06495) separates serialization,
  exemplar selection and ranking of generated layouts. It reports training-free
  in-context generation on public layout datasets. This is a useful ranking
  boundary, not evidence that a general model can safely place our subtitles.
  Training-free prompting still needs representative examples and validation;
  a future trained ranker additionally needs labeled corrections.

### Answers that govern the design

1. Greedy captions ignore future obstruction and cumulative movement; locally
   attractive alternating positions can be globally distracting.
2. Temporal optimization improves over hysteresis when looking ahead can avoid
   a short-lived move or several locally good but inconsistent choices. Hysteresis
   remains cheaper and useful for streaming/no lookahead; improvement is empirical.
3. Invalid geometry, containment, production top prohibition, configured UI
   exclusion, high-confidence forbidden occupancy and unacceptable face overlap
   are constraints. Clutter, motion, body coverage, balance and proximity are
   objectives unless an explicit safety requirement makes them constraints.
4. Saliency is a confidence-bearing interference cost, not automatically a ban.
   Semantic occupancy can still forbid a low-saliency modal or product label.
5. Speaker association is a confidence-weighted benefit. Unknown/off-screen is
   valid. Screen side is not identity; reaction shots must not fabricate speakers.
6. A VLM may return validated intent/importance suggestions. It cannot output
   authoritative coordinates, relax hard constraints or become required.
7. Deterministic Layer 4 geometry measures actual text, fits it and returns the
   footprint tested by Layer 3. Normalized coordinates alone do not ensure safety.
8. Learned ranking, gaze prediction, specialized multimodal placement models and
   preference learning require representative labels/evaluations. Defer training.
   A general VLM is not a substitute for calibrated task-specific evaluation.
9. Current evidence supports measured seeds, coarse free-space proposals,
   person/face/product/occupancy features and deterministic dynamic programming.
10. A versioned feature vector plus candidate evaluations and a scorer interface
    lets a future ranker replace node costs while constraints/temporal/layout stay.

## 5. Alternatives

| Alternative | Benefit | Reason not selected |
|---|---|---|
| Keep adding genre planners | Small local changes | Duplicated geometry, thresholds and temporal state grow |
| Expand PlacementPolicyEngine alone | Existing aggregation/filter/scorer split | Fixed-zone geometry and category exceptions would remain the core model |
| Use podcast V2 for everything | Richest relational candidates | Genre gate, heuristic speaker identity and mixed geometry/scoring ownership |
| Direct VLM coordinates | Flexible semantic interpretation | Cannot guarantee geometry, determinism, cost or hard safety |
| Pixel-grid global search | Broad position coverage | Redundant states, needless cost and unstable identities |
| Bounded candidates + constraints + pluggable scorer + temporal path | Explicit safety, reusable geometry, inspectable choices | Requires careful measurement handshake and compatibility adapters; selected |

## 6. Target data flow and contracts

```text
CanonicalSpeechPlan + AnalysisBundle -> CreativeContext -> PlacementIntent
                                      |
                            PlacementScene (references)
                                      |
             structural + creative proposals -> merge/deduplicate
                                      |
                         Layer 4 measurement
                                      |
              hard constraints -> candidate feature scoring
                                      |
                         temporal path selection
                                      |
                          PlacementTrajectory
                                      |
                compatibility adapter -> PlacementPlan
                                      |
             final geometry validation -> SubtitleState -> renderer
```

Conceptual contracts, not implemented schemas or a Stage B scaffolding list:

| Contract | Minimal fields / invariants |
|---|---|
| PlacementIntent | schema version; association target enum (none/current speaker/primary subject); protected semantic target tuple; readability/stability/proximity/center-emphasis preferences bounded to [0,1]; no pixels, font size or anchor names |
| PlacementScene | caption/segment ID; canonical display start/end; shot IDs and intervening cuts; video geometry; AnalysisBundle reference and selected frame indices; evidence coverage/freshness; manifest key; no duplicated raw buffers |
| PlacementCandidate | stable ID; structural/creative proposal provenance; relationship and optional evidence target; measured rectangle and actual visual footprint after Layer 4 measurement; alignment; optional legacy seed ID; geometry revision |
| CandidateEvaluation | candidate; immutable rejection records; feature/value/confidence tuples; named weight contributions; node cost or absent cost for rejected candidate; occupancy severity; provenance |
| PlacementTrajectory | ordered selections tied to original caption/segment IDs; evaluations; selected rectangle; previous selection; transition cost; selection/switch/fallback reasons; degraded flag; configuration/feature versions |

Introduce a contract one stage before or at the point it becomes consumed.
Stage B starts with only the minimum needed for the first executable migration
step: PlacementIntent, PlacementScene, PlacementCandidate and CandidateEvaluation
as required by that step. The table describes their direction, not fields to add
without a consumer. PlacementTrajectory normally waits for Stage E temporal
optimization; earlier introduction requires a concrete serialization/evaluation
consumer and a documented reason. Proposal and measured-candidate names below
describe lifecycle boundaries, not a requirement for additional Stage B classes.

Use frozen dataclasses, tuples and finite-value validation. Deterministic JSON
serializes references by manifest key/frame indices, not arrays. Preserve the
existing evidence objects by reference; distinguish immutable metadata from
borrowed read-only-by-contract arrays. Do not claim deep immutability without
enforcement. Newly owned reductions may be made read-only. Never freeze or copy
legacy buffers as a hidden side effect.

Do not add all future fields now. ActiveSpeakerTrack, VisualImportanceMap,
source-text, logo/UI evidence enter the scene adapter when available. Existing
source-text occupancy stays evaluation-only. Aesthetic/color evidence enters
feature extraction; a later ColorResolver can inspect the selected rectangle,
shot ID, evidence reference and local background. It does not choose placement.

## 7. Candidate generation, geometry and constraints

### Candidate sources

```text
Candidate Sources
|-- StructuralCandidateGenerator
|   |-- legacy safe seeds
|   |-- free-space candidates
|   |-- subject-relative candidates
|   |-- speaker-relative candidates
|   `-- geometry-derived candidates
`-- CreativeCandidateProposer (future extension point only)
    |-- DesignSystem suggestions
    |-- future bounded LLM/VLM suggestions
    |-- editorial composition proposals
    |-- future learned proposal model
    `-- experimental creative layouts

structural candidates + creative candidates
    -> merge -> deduplicate -> Layer 4 measurement
    -> hard constraints -> scoring -> temporal optimization
```

CreativeCandidateProposer is an architecture extension point only; do not
implement or scaffold it now. Its suggestions express composition/relationships,
never authoritative final pixels. Every proposal follows the same measurement,
hard-constraint and evaluation gates. Experimental layouts gain no production
permission merely by entering this interface. Structural generation works without
AI; any future external suggestions must be captured as explicit replay inputs.

Start structural generation with exact legacy seeds for parity. Add separately
enabled, bounded free-space and relational sources using existing evidence.
Between-speaker proposals require credible multiple-subject evidence. Merge and
deduplicate equivalent proposals deterministically before Layer 4 measurement;
if distinct proposals resolve to the same rectangle/alignment, coalesce them
while preserving their provenance before constraint evaluation.
Initial proposed cap: 24 candidates per display segment, seeds retained first.
This cap is evaluation configuration, not a permanent product rule.

Measured dynamic candidates carry rectangles rather than pretending to be named
legacy anchors. Carry forward a prior spatial candidate where legal so changing proposal
sets do not force artificial motion. Compare geometry, not names: the same
relational name can move between captions.

### Current portrait compatibility versus future vocabulary

Intersect candidate proposals with resolved policy vocabulary and current
production restrictions. The bottom/middle-center portrait restriction is
**CURRENT MIGRATION / PRODUCTION COMPATIBILITY BEHAVIOR**, not the long-term
architectural vocabulary. Preserve current production behavior and the audited
route differences during this documentation and compatibility phase.

Future portrait policies may propose side, relational, negative-space,
speaker-relative, product-relative or other creative positions after they pass
production evaluation and safety gates. Do not encode the current two-anchor set
as a permanent limitation in the generic candidate contracts or interfaces.
Dynamic side proposals can first be evaluated on landscape. A name-prefix check
is insufficient: check the actual allowed spatial region as well. The precise
non-upper boundary must be an explicit versioned policy/geometry constraint;
do not silently reuse V2's .30 clamp as a universal rule.

### Layer 3 / Layer 4 measurement handshake

```text
CandidateProposal
    -> Layer 4 measurement
    -> MeasuredPlacementCandidate
    -> ConstraintEngine
    -> CandidateScorer
    -> TemporalOptimizer
    -> selected measured candidate
    -> Layer 4 finalization
    -> geometry changed?
         no  -> continue to SubtitleState / render
         yes -> mandatory final revalidation -> SubtitleState / render
```

A measured candidate must preserve candidate identity, measured rectangle,
actual text/visual footprint (including relevant ink and animation extents),
geometry revision/version, alignment and source/proposal provenance. These are
conceptual requirements; choose the smallest concrete representation when a
consumer needs it, without freezing an oversized schema now.

The geometry tested for safety must match the geometry eventually rendered, or
final geometry must be revalidated after any transformation. Finalization compares
the actual footprint/alignment as well as the rectangle and revision; an unchanged
candidate name is not proof of unchanged geometry. Fitting, wrapping, clamping,
alignment or visual-envelope changes invalidate the earlier safety result.
Revalidation applies the applicable hard constraints to the final geometry over
the same display interval. A failure returns to the placement decision/fitting
path with diagnostics; it cannot continue to render on the earlier approval.
Changed geometry also invalidates geometry-dependent scores and transition costs
before any reselection. Layer 4 remains the geometry authority; Layer 3 remains
the placement decision/optimization authority. Reuse the existing layout engine.

Containment uses actual measured dimensions and the animation/ink envelope.
Oversized captions return to the existing Layer 4 fitting path; never shrink just
the candidate rectangle while leaving text unchanged. No renderable area is a
clear error, not an out-of-frame degraded placement.

Hard rejection reasons are structured codes with numeric observations:
invalid_geometry, frame_containment, safe_margin_violation,
prohibited_production_region, forbidden_occupancy_overlap,
unacceptable_face_overlap, platform_ui_exclusion, policy_region_disallowed.

Use the existing occupancy evaluator unchanged, including confidence >= .80 for
hard FORBIDDEN exclusion. Keep legacy thresholds/reductions in parity adapters.
For new scoring, body/product coverage is ordinarily soft; an explicitly protected
region represented by high-confidence occupancy is hard. Legacy product/person
hard rules remain intact in old planners until separately evaluated.

No legal visual candidate: select a deterministic degraded candidate only from
geometrically contained, policy-permitted candidates. If all are occupancy
forbidden, preserve candidate_overlap_severity ordering and stable-ID tie break;
report all remaining face/semantic violations. Geometry/top/UI constraints are
never relaxed. No technically feasible candidate means fitting failure, not an
unsafe pixel fallback. Retain the exact legacy all-forbidden behavior in baseline
adapters so differences are visible.

## 8. Scoring and temporal selection

Feature extraction is separate from score combination. Initial features reuse
existing person, face/head, foreground, product, clutter, motion and occupancy
measurements. Missing data has explicit availability/confidence, not a perfect
readability score. Do not call clutter a measured contrast or saliency score.

Each component emits name, raw value, normalization, confidence, weight and
contribution. Version configuration and reduction rules. Start by reproducing
each legacy scorer in its comparison adapter; do not claim one uncalibrated
weight vector is equivalent to all three. New engine costs are lower-is-better;
conversion of legacy higher-is-better scores is explicit. Stability belongs in
transition costs, avoiding a continuity bonus plus a second hidden movement cost.

Proposed deterministic recurrence for legal candidates:

```text
D[t,j] = node_cost(t,j) + min_i(D[t-1,i] + transition(i,j,t))
```

Transition cost combines normalized center distance and a switch penalty, scaled
by intent stability. Relax at cuts BETWEEN display segments; a cut during speech
does not split or move the continuously visible block. Remove unsafe states
before optimization. A safety escape takes precedence over hold/movement cost.
Speaker confidence changes semantic node cost; they do not override constraints.
Stable candidate ordering resolves exact ties.

Initial proposed bounds: windows of 16 segments, <=24 candidates, O(W*K^2)
transitions and O(W*K) backpointers. Carry committed state across windows and
compare boundary decisions with a full-sequence reference in tests. If adding a
minimum dwell constraint later, represent dwell in the DP state; do not pretend
first-order transitions enforce it. No interpolation/motion within a visible block.

Keep a greedy/hysteresis selector over identical evaluated candidates for fair
comparison. Temporal optimization is enabled only after candidate safety/scoring
passes its own evaluation gate. Synthetic cases must demonstrate both stability
and legitimate cut/safety transitions; real videos determine whether it improves.

## 9. Proposed file structure

Within `src/_3_creative/placement/`:

- contracts.py: only contracts and rejection/feature records needed by the next consumer.
- intent.py: deterministic CreativeContext -> bounded objectives.
- scene.py: reference-only interval selection and evidence aggregation.
- candidates.py: bounded seed/relational/free-space proposals.
- constraints.py: visual/policy checks calling shared occupancy functions.
- scoring.py: explicit features, weights and scorer boundary.
- temporal.py: selectors and transition costs.
- engine.py: thin orchestration only.
- compatibility.py: legacy output/score adapters.
- diagnostics.py: add only when serialization/comparison warrants a module.

Layer 4 retains pixel geometry; extend its existing geometry/layout utilities as
needed instead of placing another pixel resolver in Layer 3. Core contracts and
models remain backward compatible. Existing planner files and re-export shims
remain. Do not scaffold empty extension modules in Stage B.
This is an eventual module map, not a list of files to create immediately.
CreativeCandidateProposer and other future concepts get no empty modules.

## 10. Migration gates and rollback

| Stage | Concrete change | Required gate | Rollback | Status |
|---|---|---|---|---|
| A | Audit, research and this design | Review consistency with actual routing; record baseline results | Documentation only | COMPLETE |
| B | Minimum contracts for the first executable migration step + focused validation/serialization tests | Identify the next consumer for each contract/field; no new runtime route; immutable metadata/reference identity tests | Revert the isolated contract addition | COMPLETE |
| C | Compatibility / Layer 4 measurement adapters: extract shared primitives with old wrappers | Exact old output parity, including rounding and fallback ties | Revert individual extraction | COMPLETE |
| D | Candidate generation, constraints and scoring: evaluation engine, legacy seeds then bounded dynamic candidates, explicit feature diagnostics | Same evidence/timeline/measurement for both arms; no extra analysis; safety metrics | Disable evaluation entry; production unchanged | IMPLEMENTED |
| E | Greedy + temporal trajectory selection: PlacementTrajectory, DP selector over candidate evaluations | Compare identical candidates with hysteresis, test cuts/unsafe escape/window seams | Select legacy/hysteresis evaluator | IMPLEMENTED |
| F | Controlled opt-in pipeline integration: generic engine on interview/genre evidence, pipeline routing flag | Full suite plus dedicated real-video/render/audio checks | Route switch back to prior planner with original config | IMPLEMENTED (VALIDATION IN PROGRESS / PENDING REAL-VIDEO ACCEPTANCE) |
| G | Default production ownership / legacy removal | Per-archetype safety/stability gates; NORMAL identical; no top anchors; valid exports/audio | Retain legacy route until rollout proven; additive revert, no history rewrite | NOT STARTED |

Current production routing:
- `placement_engine="legacy"` remains the production default.
- `placement_engine="spatiotemporal"` is an explicit opt-in evaluation and migration route.
No default production switch occurs merely because the engine exists. Stage F validation must pass real-video matrix gates before any production promotion consideration.

## 11. Tests and real-video evaluation

Existing relevant coverage: test_phase3_placement.py, test_adaptive_placement.py,
test_placement_preferences.py, test_placement_policy.py, test_podcast_placement.py,
test_podcast_stability.py, test_podcast_v1_1.py, test_podcast_v2.py,
test_occupancy_track.py, test_subtitle_modes.py, test_creative_context.py,
test_creative_production.py, test_pipeline_integration.py, test_design_systems.py
and cache/bundle/source-text tests. Preserve expectations unless behavior change
is explicitly the subject of a separately measured migration stage.

New focused cases by stage:

- B: frozen metadata, defensive tuple conversion, finite/range validation,
  deterministic JSON roundtrip, duplicate IDs, invalid intervals, reference identity.
- C: floor/ceil versus round parity, uint8/float maps, empty evidence,
  occupancy .80 boundary, exact interval endpoints, all-forbidden ordering.
- D: bounded deterministic candidates, no upper production outputs and current
  portrait compatibility restrictions (not a permanent future vocabulary limit),
  measured footprint/ink containment, face rejection, costly versus forbidden,
  no legal candidate, missing evidence provenance, final-clamp revalidation,
  component visibility, zero decoder/inference/ASR calls (spies that fail if called).
- E: no tiny-improvement oscillation, useful lookahead, cut relaxation, safety
  escape, same-name geometry movement, stable tie-breaking, window-boundary carry,
  no within-block movement and no mid-speech cut relocation.
- F/G: real run_pipeline routing, unchanged NORMAL including manual top handling,
  empty-track equivalence, occupancy hold tails, layout/occlusion order, render
  validity, source audio preservation and full regression suite.

Stage A baseline validation (2026-09-21): local `.venv/Scripts/python.exe -m pytest`
on test_phase3_placement.py, test_placement_policy.py, test_podcast_placement.py,
test_podcast_stability.py, test_podcast_v1_1.py, test_podcast_v2.py,
test_occupancy_track.py, test_subtitle_modes.py and test_creative_context.py:
**173 passed, 8 subtests passed in 8.19 seconds**. This is a focused baseline,
not a full-suite result or real-video acceptance of the proposed engine.

Add `scripts/evaluate_spatiotemporal_placement.py` at Stage D. It should consume
the production AnalysisBundle/cache and the SAME canonical speech/plans and
measured geometry for all arms. Existing V2 scripts use separate pickle caches;
do not propagate that cache convention. Capture the actual routed production
result, not only a manually chosen planner labeled as production.

Use ONLY dedicated `assets/inputs/` videos. Proposed matrix:

| Archetype | Input |
|---|---|
| Interview | smriti_mandhana_emotions_interview_clip.mp4, tom_holland_social_anxiety_01.mp4 |
| Talking head | how_to_speak_better_clip.mp4, psychology_of_discipline_clip.mp4 |
| Product / portrait | asus_product_tech.mp4 |
| Short-form / portrait | dying_father_promise_story_clip.mp4 |
| Additional motion/content coverage | breaking_habits_neural_trick_clip.mp4, you_are_not_lazy_motivation_clip.mp4 |

These files exist locally. Filenames do not prove visual busyness; inspect sample
frames before assigning that label. Report coverage gaps rather than substituting
`benchmarks/inputs/`. No real-video evaluation of the new engine has run at Stage A.

Metrics per clip and aggregate: exact forbidden collisions/duration/severity;
face/person/product overlap (peak and duration-weighted); source overlay overlap
only when evidence exists; candidate counts and rejection reasons; degraded
counts; switch counts including in-shot switches; normalized movement distance;
clutter/motion feature distributions; placement p50/p95/runtime; cold/warm analysis
and end-to-end pipeline timing. Report per-route geometry and final-ink results.
Detector-relative scores are not ground truth: manually review representative
collision, escape, cut and uncertainty frames/contact sheets.

One initial analysis may decode/infer on a cache miss; the new placement arm must
add zero such calls. Export rendering and optional contact-sheet decoding are
evaluation work, measured separately from placement. Never hide those costs.

Promotion requires no new technical safety violations; occupancy/face results
must improve or match the baseline, with every unavoidable degraded case reviewed.
NORMAL must match exactly. Stability should not worsen without a documented
safety benefit. Numeric performance budgets and acceptable visual tradeoffs must
be set from measured baselines, not invented in this design.

## 12. Documentation and intentionally unchanged scope

- This file is the placement migration reference, explicitly stage-labeled.
- CREATIVE_ENGINE_ARCHITECTURE.md should link here as the target placement
  specialization; do not claim the new engine is implemented.
- Earlier placement-rewire proposals are archived in Git history; this file is
  the current placement migration reference.
- PHASE_0_OCCUPANCY_IMPLEMENTATION.md remains the historical implementation report;
  shared occupancy semantics remain authoritative for compatibility.
- README receives a migration reference without advertising unshipped features.
- SYSTEM_ARCHITECTURE.md changes only when runtime reaches a new stage.
- AGENTS.md already expresses stable boundaries; no temporary migration plan there.

First implementation phase does not alter routing, anchors, style, fonts, model
configuration, ASR/chunking, display timeline, renderer, source-text detector
status, occupancy tiers or NORMAL behavior. It does not implement color/aesthetic
engines, saliency inference, active-speaker models, learned ranking or RL.

Main risks: stale evidence; misidentified speakers; geometry drift after scoring;
inconsistent anchor naming; broad exception fallbacks; unreliable score parity;
window-boundary churn; and evaluation-only vocabularies leaking into production.
Mitigate with explicit coverage/provenance, same-input comparisons, final geometry
checks, structural dependency tests and staged opt-in routing. Keep legacy planners
until callers and artifacts no longer depend on them. No algorithm is retired
solely because this document proposes its replacement.

## 13. Stage B implementation record (historical contract snapshot)

This section records the initial Stage B contract design. The proposed consumers
below are planning notes from that checkpoint, not current routing: the opt-in
spatiotemporal engine now uses these contracts as described in Stage F.

| Contract / exact fields | Original planned consumer and ownership |
|---|---|
| PlacementIntent.protected_targets | Adapter evaluation records which existing face/person/product evidence channels the semantic request protects. Owns a sorted unique tuple of semantic labels; no new thresholds or weights. Safety requirements remain independent of this request. |
| PlacementScene.caption_index | Adapter diagnostics correlate with the existing ordered CaptionPlans; no duplicate caption text or speech plan. Owns only the nonnegative index. |
| PlacementScene.display_start, display_end | Adapter passes the existing canonical display interval to occupancy and visual evaluation, including hold tails. Values are supplied by the existing display-interval helper, not recomputed by the contract. |
| PlacementScene.analysis | Adapter reads video dimensions/duration from the manifest and frames/occupancy from the exact AnalysisBundle reference. No duplicated maps, video object, manifest field or occupancy track. |
| PlacementScene.sample_indices | Adapter identifies the existing samples used for visual feature measurements. Owns sorted unique positions in the bundle's frame tuple; does not select samples or prescribe temporal sampling. Empty explicitly means no selected samples. |
| PlacementCandidate.candidate_id | Adapter comparisons identify a candidate independently of anchor name/geometry. Owns a nonempty identifier; uniqueness across candidate sets belongs to the future set owner. |
| PlacementCandidate.source | Adapter diagnostics identify the producing legacy proposal path/version. Owns a nonempty provenance label. |
| PlacementCandidate.placement | Adapter retains the existing measured Placement by reference. Rectangle, alignment and legacy seed identity remain in Placement's x/y/width/height, text_alignment and name, with no duplicate fields or resolver. |
| PlacementCandidate.visual_bbox | Adapter retains the existing Layer 4 measure_final_visual_bbox result for measured-footprint safety comparisons. Owns its immutable four-value pixel tuple. |
| PlacementCandidate.geometry_revision | Adapter/finalization comparisons identify the measurement revision; an anchor name alone cannot identify measured geometry. Owns a nonempty revision label; the contract does not perform finalization. |
| CandidateEvaluation.candidate | Adapter diagnostics retain the evaluated candidate by reference, without mutating it. |
| CandidateEvaluation.rejections | Adapter captures (machine-readable code, detail) records from legacy safety checks. Owns sorted unique-code immutable pairs. Multiple observations for a reason must be represented in its detail/features. |
| CandidateEvaluation.features | Adapter captures named raw legacy measurements, including signed clearance. Owns sorted unique-name finite numeric pairs; does not impose a false universal [0,1] range. |
| CandidateEvaluation.contributions | Adapter exposes available named cost terms separately from raw observations. Same immutable pair representation; empty when unavailable, never fabricated by the contract. |
| CandidateEvaluation.cost | Adapter records an explicitly lower-is-better cost after conversion of legacy quality scores. Optional for unscored accepted candidates, necessarily absent for rejected candidates; no scorer is implemented. |
| CandidateEvaluation.occupancy_severity | Adapter retains the shared candidate_overlap_severity result for degraded comparison: nonnegative summed overlap and occupancy cost in [0,1]. Optional when not evaluated. No overlap computation is duplicated. |

All four types provide explicit to_dict/to_json diagnostic projections. Metadata
and pair ordering are deterministic; JSON rejects non-finite values. Pure value
records can be reconstructed using their constructors and the existing Placement
constructor. No archive loader, durable schema/version protocol or replay adapter
is added. Scene serialization contains the manifest key, bundle schema version,
occupancy detector identities, sample positions and source frame indices, never
raw arrays. The frame manifest does not uniquely identify occupancy output, so
this projection must not be treated as a self-contained evidence archive. Replay
would need the original bundle or a future explicit evidence-resolution contract.

Construction validates finite values, positive rectangle/visual extents, supported
existing alignment values, nonempty IDs, unique record names and sample indices,
sample bounds, and 0 <= display_start < display_end <= manifest duration. Negative
measured origins remain representable for later containment rejection; metadata
validation does not implement spatial safety policy. Evidence buffers retain their
identity, contents and original writable flags. Scene equality is identity-based
to avoid comparing borrowed NumPy arrays by value.

Deferred at the Stage B/C1 checkpoint: association/speaker identity, preference weights, shot state, additional
confidence/provenance models (existing evidence retains its confidence), new
occupancy result types, trajectories, generators, scorers, constraints, adapters
and production integration were deferred at that checkpoint. The subsequent
Stage C1 adapter and Stages D–F are recorded below. Production integration is
now opt-in; real-video acceptance remains outstanding and legacy remains default.

## 14. Stage C1 implementation record (historical milestone)

The notes and test counts in this section describe the original Stage C1
implementation checkpoint. The adapter is now consumed by the opt-in placement
engine; the following “no production caller” statements refer only to the
pre-integration checkpoint, not current Stage F routing.

`src/_3_creative/placement/compatibility.py` adds
`measure_legacy_placement(plan, placement, engine, *, candidate_id, source,
geometry_revision) -> PlacementCandidate`. It calls the supplied LayoutEngine's
`measure_final_visual_bbox(plan, placement)` once, retaining its exact bounds and
the original Placement reference. Identity, provenance and revision are supplied
by the caller. At the time of this checkpoint, no production caller imported
this adapter.

The adapter performs no generation, selection, safety evaluation, occupancy
evaluation or geometry repair. Existing Layer 4 positioning remains authoritative;
negative or out-of-frame bounds returned by it remain observations, not certified
safe placements. No finalization or final revalidation is implemented in C1.

Eighteen focused cases verify direct measurement parity, unchanged inputs,
determinism, coordinate remeasurement, independent identity/revision, portrait and
landscape bottom/center/side fixtures, V3 shadow envelopes and absence of decoding,
vision, ASR, analysis-cache writes, planner selection and bottom-margin repair.
Stage B and relevant layout/V3/pipeline tests passed (133 combined); the full
suite passed with 1520 tests and 161 subtests, with two existing Pillow warnings.

## 15. Stages D, E, and F implementation record

- **Stage D (Candidate generation, constraints, scoring):** Implemented in `src/_3_creative/placement/` across `candidates.py` (bounded seed/relational/free-space proposals), `constraints.py` (Layer 4 margin, frame containment, forbidden occupancy checks), and `scoring.py` (explicit feature extraction and linear cost calculation). Zero extra vision inference or ASR calls.
- **Stage E (Greedy and dynamic-programming temporal selection):** Implemented in `temporal.py` and `engine.py`. Provides both greedy and Viterbi dynamic programming trajectory selection with transition cost optimization, lookahead, and cut-relaxation. Captions maintain stable base anchors across display intervals.
- **Stage F (Controlled opt-in pipeline integration):** Integrated in `src/pipeline.py` and `src/cli.py` via `placement_engine="spatiotemporal"`. Production default remains `placement_engine="legacy"`. Real-video evaluation harness provided in `scripts/evaluate_spatiotemporal_placement.py` comparing legacy, greedy, and temporal arms on shared evidence.
