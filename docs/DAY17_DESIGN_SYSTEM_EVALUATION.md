# Day 17: first deterministic DesignSystem

Status: **NEEDS MORE TUNING; remains evaluation-only.** No production promotion or automatic category selection. Evaluated on September 18, 2026.

## 1. Architecture discovered

The canonical Layer 0–5 pipeline already had registered bundled fonts and palettes, `CaptionPlan.primary_span` / `keyword_spans`, phrase prominence resolution, word timestamps, resolved typography lines, word styling, visual occupancy maps, deterministic text measurement and containment, and a production RGBA renderer/compositor. Existing caption treatments and placement presets were production behavior to preserve. In particular, their semantic projections were not suitable for reuse as an immutable presentation-only contract.

The implementation adds authored grammar in Layer 3, translates that grammar into existing Layer 4 text/layout primitives, and passes existing `SubtitleState` objects to Layer 5. It adds neither a font registry nor a renderer. Content category remains descriptive semantic evidence; it never selects the DesignSystem.

## 2. Files created

- `src/_3_creative/design_systems/contracts.py`: frozen grammar, policy, visual roles and display beats.
- `src/_3_creative/design_systems/__init__.py`: authored definition and explicit resolver/registry.
- `src/_3_creative/design_systems/resolver.py`: role, composition, beat and visual candidate decisions.
- `src/_4_layout/design_system_layout.py`: composition compilation, measurement, fitting and contained candidates using `LayoutEngine`.
- `src/core/design_system_execution.py`: cross-layer execution and source-word coverage validation.
- `scripts/evaluate_design_system.py`: explicit reproduction/generalization harness.
- `tests/test_design_systems.py`: 43 focused tests, including parameterized cases.
- `benchmarks/reference_designs/cinematic_kinetic_editorial/f1_reference_annotation.json` and `README.md`: sampled reference annotation and readable table.
- `benchmarks/reference_designs/cinematic_kinetic_editorial/resolved_policy.json`: exact evaluated policy snapshot, not a second runtime definition.
- This walkthrough.

## 3. Existing files modified

- `src/_3_creative/palette/palette_registry.py`: registered explicit motorsport palette; automatic palette mapping unchanged.
- `src/core/models.py`: frozen per-word presentation style, optional state background, optional explicit evaluation selector.
- `src/_4_layout/layout.py`: optional per-word styling and snapshot positioning through existing geometry; preserves raw/aligned timestamp metadata.
- `src/_5_render/renderer.py`: optional solid state background; transparent overlay remains the default.
- `src/pipeline.py`: guarded evaluation branch and appropriate coverage/diagnostic handling.
- `docs/CREATIVE_ENGINE_ARCHITECTURE.md` and `docs/SYSTEM_ARCHITECTURE.md`: evaluation status links.

No dependency changes, broad cleanup, ASR changes or transcript chunker changes.

## 4–5. Generic contracts

`DesignSystem` is frozen authored grammar: typography, cadence, variants, emphasis, composition vocabulary, placement vocabulary, motion, continuity and descriptive eligibility. Registry construction rejects duplicate IDs. Font keys and weights must resolve to bundled files, and variants reference existing palette IDs. Resolution contains no randomness.

`CreativePolicy` is the minimal frozen resolved system, variant, palette, presentation mode and evaluation-only boundary. It exposes `allowed_placements` and canonical sorted JSON serialization. `WordPresentation` carries original word index, visual role and an independent accent boolean. `EditorialBeat` carries original caption/word indices, display interval, composition, segment identity, reset reason and cut annotation. These are display instructions, not replacement semantic plans.

## 6–7. Exact system and variant

The complete evaluated data is in [resolved_policy.json](../benchmarks/reference_designs/cinematic_kinetic_editorial/resolved_policy.json); runtime authority remains the Python definition and typed defaults.

| Field | Value |
|---|---|
| System / family / variant | `cinematic_kinetic_editorial_v1` / `cinematic_editorial` / `motorsport_red` |
| Energy / motion / semantic intensity | high / low / high |
| Descriptive genres | cinematic_story, sports, entertainment, trailer, documentary, product_story |
| Descriptive pace / preferred formats | medium, fast / landscape, cinematic_wide |
| Typography | heavy geometric grotesk, uppercase, body 800, hero 900 |
| SUPPORT / BODY / KEY / HERO / MEGA | 0.60 / 1.00 / 1.20 / 1.50 / 2.00 |
| Visible word budget / MEGA budget | 5 / 1 |
| Body / accent / shadow | `#FFFFFF` / `#FD060A` / `#000000` |
| Emphasis | phrase-based, scale and color independent |
| Placement | composition-aware; negative-space preference; avoid faces but no policy-level hard prohibition |
| Allowed evaluation regions | upper-left, upper-right, mid-left, mid-right, center, center-over-subject |
| Entry / update / exit | hard cut / hard cut / hard cut |
| Cadence targets | 220 ms minimum; preferred 300–600 ms; completed phrase hold 500–1000 ms |
| Continuity | semantic resets enabled; preserve speech across cuts; cut alone does not reset typography |
| Modes | live overlay supported; typographic interstitial experimental |
| Variation | deterministic; no seeded selection |

## 8. Bundled font and adjustment

Actual registered Montserrat ExtraBold and Montserrat Black provide the requested weights. Some familiar font aliases resolve to different bundled faces, so the policy uses the actual Montserrat registry keys. This is a close bundled geometric choice, **not an identification of the F1 font**.

After inspecting the first exports, base size increased from 7.5% to 12% of frame height; the initial output was too small for editorial typography. The role ratios remain exactly as specified. Layer 4 uniformly fits the complete segment into its available region. Final smallest base sizes were 37 px for F1 and 64 px for Smriti. Preferred cadence ranges are authored targets, not a promise that speech permits every state to meet them.

## 9–10. Semantic mapping and function words

Canonical primary words become HERO; an isolated primary word can become MEGA. Canonical keyword words become KEY unless primary prominence takes precedence. Other grammatical function words become SUPPORT; remaining content words become BODY. Semantic annotations always outrank function-word de-emphasis. Accent derives separately from keyword membership. A primary-only MEGA can remain white, while an accented keyword can remain KEY. Maximum one MEGA per display segment is enforced.

The grammatical function-word set includes articles, pronouns, auxiliaries, prepositions and conjunctions, including contractions. It contains no reference phrases. It is currently English-oriented. Neither semantic spans, source text nor source word timestamps are modified; uppercase is display-only.

## 11. Composition grammar

All seven intents are implemented and occurred in both evaluation videos. Deterministic selection uses word count, visual roles, accent membership, function-word structure and portrait geometry:

- SINGLE_HERO: one visible segment word (the name does not invent semantic importance).
- HERO_SANDWICH: primary words between surrounding words.
- SUPPORT_HERO_STACK: supporting prefix before primary words.
- VERTICAL_BUILD: narrow multiword content or longer function/content structures.
- ASYMMETRIC_STACK: longer phrases with primary hierarchy.
- INLINE_ACCENT: remaining accented phrases.
- COMPACT_PHRASE: remaining compact content.

Layer 3 chooses the intent. Layer 4 compiles semantic rows into existing resolved caption lines, measures fonts, fits and clamps geometry. Complete segment geometry is reserved before progressive reveal, preserving one base position throughout the segment. Instantaneous rearrangement inside a continuing phrase is deferred; some reference builds change composition more aggressively.

## 12. Placement and safety

Only the explicit policy exposes upper placements. Layer 3 scores Layer 4's measured candidates against real face, person, clutter and motion evidence across the entire phrase. Deterministic tie-breaking uses policy order. Layer 4 preserves configured safe margins and frame containment, including the rendered visual bounds.

Controlled subject overlap is permitted only in this policy. `center-over-subject` currently shares centered geometry and carries an additional penalty; it is a represented capability, not a sophisticated subject-relative placement implementation. Conservative occupancy scoring and deterministic ties often favor upper-left, unlike the reference. Global production face safety and upper-anchor filtering are unchanged.

## 13. Cadence, builds, resets and continuity

The evaluation beat resolver uses existing captions, punctuation, 300 ms pauses, authoritative spans and original word onsets. The five-word budget creates display windows without rewriting speech chunks. Short semantic spans are kept together when possible. Nearby onsets coalesce and reveal at the latest onset, never before speech evidence permits. All source word indices must remain covered.

Caption, pause, punctuation and density boundaries reset a display segment. Scene cuts during speech do not. Cuts can trim a silent post-speech tail, consistent with repository stability rules. Completed phrases attempt a 500 ms hold, constrained by the next phrase, media end or silent-tail cut. The preferred 300–600 ms state range and 1000 ms hold upper preference are metadata for further tuning, not a scheduler that stretches speech.

Final constrained states can be shorter than 220 ms: 8/60 F1 states and 12/111 Smriti states. Longest states were 1060 ms and 1620 ms respectively. Caption boundaries remain too coarse for some reference semantic micro-beats. This resolver remains evaluation-only pending a production semantic phrase-lifetime contract.

## 14–15. Motion and interstitial

Entry, update and exit are hard cuts. No bounce, spring, rotation, blur, fly-in or motion roulette was introduced. Progressive reveal uses discrete states, not decorative motion.

Experimental `TYPOGRAPHIC_INTERSTITIAL` uses a black RGBA state background through the existing renderer and compositor, preserving white/red variant typography. A 2.21-second export was encoded and decoded for review. Automatic switching between overlays and interstitials is not implemented. The F1 black proof canvas is separately an evaluation accommodation for captions already burned into the supplied source, not inferred interstitial scheduling.

## 16. Reference annotation

[Annotation and readable summary](../benchmarks/reference_designs/cinematic_kinetic_editorial/README.md): 85 sampled typography states, 43 build groups, 42 continuations, 56 overlay states, 29 interstitial states, and 11 observed inside-state cuts. Fields include time, text, line/role hierarchy, accent, composition, region, inferred semantic span, build/reset relationship and cut notes.

Annotations were inspected at 200 ms detail intervals, with approximately ±200 ms boundary uncertainty. Very brief states may be missing. Semantic labels are inferred from visible treatment, not access to the reference creator's semantic plan. Logo-only and later racing-only sections are explicitly excluded. This is sampled evaluation ground truth, not training data or a claim of exhaustive frame-accurate annotation.

## 17. Reproduction results

F1 generated 60 states / 32 segments / 23 captions from 104 unchanged ASR words. Policy/layout and all raster states matched repeated execution, including a separate-process replay after the final edits.

| Metric | Result | Reference observations |
|---|---:|---:|
| Visible text agreement | 44.76% | 85 |
| Semantic phrase agreement | 10.00% | 25 nonempty inferred spans |
| Composition agreement | 17.65% | 85 |
| Placement region agreement | 3.53% | 85 |
| Accent role agreement | 41.41% | 85 |
| Scale role agreement | 17.88% | 85 |
| Progressive build agreement | 48.24% | 85 |
| Reset agreement | 48.24% | 85 |
| Mean state start / end difference | 157 / 185 ms | 80 overlapping states |
| Mean visible density difference | 1.44 words | 85 |
| Cross-cut continuity agreement | 4/11 (36.36%) | 11 cuts |

Matching uses greatest temporal overlap, then text agreement. Missing output scores zero in agreement denominators. Timing scores exclude five missing states and have uncertainty comparable to their mean values. Accent/scale comparisons use token lookup, which can conflate repeated words. Composition compares generated segment intent with annotated visible-state intent. Progressive/reset metrics use equivalent binary continuation tests and are not independent evidence. These metrics diagnose grammar mismatch; they do not establish pixel equality or production quality.

## 18–19. Strongest matches and largest gaps

The heavy white/red uppercase identity, hard cuts, small function words and stacked hierarchy are recognizable. White GAMBLING beneath smaller A and red COMBAT demonstrate useful independent scale/accent treatment. Some short states such as OH and THROUGH agree in visible text and roles, although placement differs.

The largest gaps are upstream ASR omissions/substitutions, different semantic emphasis, conservative placement, caption-boundary resets and reserved rather than recomposed progressive geometry. Examples of preserved ASR problems include missing opening words and DAYTONA recognized as DAY JONES. The harness deliberately does not repair these from the annotation. Spoken brand names are rendered as text; source logo assets are not recreated. Full reference reproduction is not achieved.

## 20. Cross-video generalization

The same policy ran on `assets/inputs/smriti_mandhana_emotions_interview_clip.mp4`: 177 words, 42 captions, 58 segments and 111 states. All seven compositions occurred, and source integrity and raster determinism passed. Both videos have identical policy SHA256:

`16a5c706cb310cf2257209ba27eea83bc15bfbf4b2df9e301f468f9c101d996a`

The semantic category input differs appropriately (cinematic-story versus sports); policy values do not. Encoded frames show readable white/red hierarchy and stable negative-space placement. POWER OF AMBITION works well. Tall stacks sometimes crowd the subject silhouette, and mixed-language ASR fragments create awkward emphasis such as an oversized 14. This demonstrates reusable execution and family resemblance, not successful editorial judgment in every phrase. Burned-in source UI/watermarks remain in the source video.

## 21–23. Tests and golden before/after

- Actual pre-change baseline: **1242 passed, 161 subtests**, two existing Pillow deprecation warnings.
- Focused DesignSystem suite: **43 passed**.
- Final complete suite: **1285 passed, 161 subtests**, the same two warnings, 79.31 seconds.
- Determinism: both same-process repeated execution and fresh-process replay matched policy, geometry and every state raster for both videos. Encoded MP4 byte equality is not asserted.
- Real explicit pipeline override completed ASR, vision, layout and export: 10 captions / 21 states in the smoke configuration.
- The decoded pipeline smoke frame shows the new large hierarchy plus the small captions already burned into that source; it does not demonstrate subtitle removal.
- Export dimensions/frame counts were checked and actual encoded frames inspected; export timing uses the existing validator's tolerance, not source frame-byte identity.

The requested **8 captions / 1 lower-left / 7 lower-right / 0 emergency bottom-center-safe** fixture matches **before and after** through the existing `evaluate_video_target` placement evaluation with `ContentCategory.PODCAST_INTERVIEW`, legacy word timing and the fixture's vision configuration. Reports are under `outputs/day17/{before,after}/placement_evidence/report.json`.

A separate full production pipeline run with V3, dynamic captions, smart placement and phrase-aware chunking produced **9 captions / 2 middle-left / 7 middle-right** both before and after. That configuration is not the eight-caption fixture. Both results are recorded rather than changing production to force a desired count. Full pipeline captures and rendered videos are under `outputs/day17/{before,after}/golden.{json,mp4}`. Existing evaluator counterfactual rejection diagnostics are not counted as new placement regressions.

## 24–26. Production impact, deferrals and recommendation

Default NORMAL and CREATIVE routing are unchanged. `PipelineConfig.design_system_evaluation=("cinematic_kinetic_editorial_v1", "motorsport_red")` is an explicit opt-in; unsupported NORMAL, non-V3, AI or occlusion combinations fail clearly. The standalone harness also requires explicit system and variant arguments. Upper placement and overlap permissions remain scoped to this evaluation branch.

Deferred: production promotion, CreativeDirector, LLM/VLM decisions, automatic eligibility routing, additional families, seeded ranking, arbitrary scene switching, logo replacement, complex scene consistency, automatic interstitial scheduling and a production semantic micro-beat lifetime contract.

**Recommendation: NEEDS MORE TUNING. Keep this library entry evaluation-only.** The architecture works end-to-end and preserves production behavior. Low composition/placement/semantic agreement prevents calling the reference reproduced or approving the design library.

## 27. Exact Day 18 next step

Improve and evaluate the deterministic semantic beat-to-composition contract: refine the existing sampled annotation to word-onset/cut accuracy, identify caption-boundary versus semantic-span errors separately from ASR errors, and tune phrase lifetime and composition/negative-space scoring against both frozen videos. Preserve canonical semantic fields and the same production regression gates. Establish explicit quality acceptance thresholds before requesting design-library promotion. Do not add automatic selection or an LLM/VLM director.

## Reproduction commands

Run from the repository root with the repository environment. Omit `--words` to obtain fresh ASR; include the saved word JSON to reproduce the measured deterministic evidence. The supplied reference was copied to the dedicated ignored input location. Large media and generated outputs are not committed.

```powershell
.venv/Scripts/python.exe -m scripts.evaluate_design_system --video assets/inputs/f1_cinematic_editorial_reference.mp4 --words outputs/day17/f1_final/source_words.json --system cinematic_kinetic_editorial_v1 --variant motorsport_red --category cinematic-story --annotation benchmarks/reference_designs/cinematic_kinetic_editorial/f1_reference_annotation.json --proof-background --output outputs/day17/f1_final
.venv/Scripts/python.exe -m scripts.evaluate_design_system --video assets/inputs/smriti_mandhana_emotions_interview_clip.mp4 --words outputs/day17/smriti_final/source_words.json --system cinematic_kinetic_editorial_v1 --variant motorsport_red --category sports --output outputs/day17/smriti_final
.venv/Scripts/python.exe -m pytest tests/test_design_systems.py -q
.venv/Scripts/python.exe -m pytest -q
```

Existing eight-caption golden API: `scripts.evaluate_visual_analysis_accuracy.evaluate_video_target('tom_holland_12s', 'assets/inputs/tom_holland_production_test_12s.mp4', ContentCategory.PODCAST_INTERVIEW, output_directory)`.

## Artifact index

All paths below are relative to `D:/magic-hour-intern/` and intentionally ignored generated output unless stated otherwise.

| Artifact | Path |
|---|---|
| F1 report / readable report | `outputs/day17/f1_final/report.json`, `README.md` |
| F1 source-versus-proof video | `outputs/day17/f1_final/comparison.mp4` |
| F1 generated proof video | `outputs/day17/f1_final/design.mp4` |
| F1 comparison frames / contact / decoded export review | `outputs/day17/f1_final/frames/`, `contact_sheet.jpg`, `encoded_review.jpg` |
| Cross-video report / readable report | `outputs/day17/smriti_final/report.json`, `README.md` |
| Cross-video live overlay | `outputs/day17/smriti_final/design.mp4` |
| Cross-video frames / contact / decoded export review | `outputs/day17/smriti_final/frames/`, `contact_sheet.jpg`, `encoded_review.jpg` |
| Interstitial video / report / decoded review | `outputs/day17/interstitial/design.mp4`, `report.json`, `encoded_review.jpg` |
| Actual pipeline override video / report | `outputs/day17/pipeline_smoke/design.mp4`, `report.json` |
| Golden evidence before / after | `outputs/day17/before/placement_evidence/report.json`, `outputs/day17/after/placement_evidence/report.json` |
| Full production before / after | `outputs/day17/before/golden.json`, `outputs/day17/after/golden.json`; sibling `golden.mp4` files |
| Export inspection | `outputs/day17/export_inspection.json` |
| Fresh-process determinism | `outputs/day17/fresh_process_determinism.json` |
| Consolidated golden equality check | `outputs/day17/golden_verification.json` |
| Source annotation inspection sheets | `outputs/day17/reference_inspection/contact_0.jpg` through `contact_3.jpg`; `detail_0.jpg` through `detail_5.jpg` |
| Test logs | `.tmp/day17-baseline-tests.log`, `.tmp/day17-focused.log`, `.tmp/day17-final-tests.log` |

Each final evaluation directory also preserves source ASR JSON and measured vision evidence for replay. Original source imagery already has typography; the F1 proof isolates generated typography on black and retains the unmodified reference alongside it. No clean-footage reproduction is claimed.
