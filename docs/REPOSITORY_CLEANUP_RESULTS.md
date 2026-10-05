# Repository cleanup results

Cleanup of the 754-file starting tree; no commits or pushes were made. User-authorized concurrent manual-template margin work is preserved. Concurrent opt-in subject-relative placement edits in `placement.py` and `pipeline.py` are also preserved and belong to that separate work, not this cleanup.

The pre-edit inventory and decision log is [REPOSITORY_CLEANUP_AUDIT.md](REPOSITORY_CLEANUP_AUDIT.md). This report records actual outcomes; DEFERRED entries override preliminary deletion candidates.

## Results and limits

- Removed root shims and injected module aliases; all repository consumers use canonical layer imports.
- Removed the public generation selector, duplicate style enum/aliases, evaluation-only DesignSystem orchestration, retired podcast short-form renderer, and pass-through style selector.
- The selectable template catalog contains exactly seven IDs. Legacy preset construction data, persisted style booleans, and internal renderer branches remain protected migrations.
- Organized scripts and manifests; consolidated current architecture, template, benchmark, placement and font documentation.
- Archived generated artifacts outside the checkout before removal; bundled fonts, licenses and required detector remain.

## Before and after statistics

| Metric | Before | Proposed tracked tree after cleanup |
|---|---:|---:|
| tracked_files | 754 | 639 |
| python_files | 296 | 278 |
| test_files | 109 | 108 |
| scripts | 49 | 48 |
| docs | 25 | 7 |
| tracked_binary_bytes | 129,330,015 | 72,892,365 |

After counts include existing tracked files and nonignored new source files; deleted files and old move locations are excluded. The Git index is unchanged until commits are prepared. Scripts count includes package initializers; binary bytes use the original binary inventory excluding text extensions (the initial raw decode heuristic misclassified a historical text document). No new binary is introduced.

Removed binary bytes: 56,437,650. Required binary bytes retained: 72,892,365.

## Validation

| Check | Result |
|---|---|
| Initial full suite | 1,913 passed, 4 failed, 166 subtests passed |
| Final full suite | 1,894 passed, 160 subtests passed, 2 Pillow deprecation warnings; 212.62 s |
| Fresh-process imports and dynamic startup | 34 passed |
| Final style-mode rejection/resolution | 7 passed, 8 subtests passed |
| Final targeted import/style/export/benchmark checks | 34 passed, 8 subtests passed; one pre-existing pytest cache permission warning |
| Source compilation | `python -m compileall -q src scripts web` passed |
| Studio HTTP startup | `/`, `/api/presets`, `/api/formats`, `/api/active-job` returned 200; JSON parsed |
| Final shared-checkout placement/margins/integration tests | 114 passed, 8 subtests passed; includes preserved concurrent edits |
| Manual template/Normal smoke | All 14 portrait/landscape cases encoded, probed, sealed, reloaded and replayed |
| Cleanup-only baseline pixels and states | All 14 cases had identical sampled RGBA hashes and portable approved-state snapshots |
| Production benchmark | 8 dedicated full-video exports + real bare CLI output verified with production media/audio contract |
| Diff whitespace | `git diff --check` passed |
| Dependencies and required font/model assets | No changes to dependency declarations, bundled fonts or required model assets |

Initial failures: three outdated tests asserted automatic manual-template selection; they now test the already-current context/profile contract. One real CreativePlan save failure involved NumPy booleans from occupancy/geometry; encoding now preserves the JSON boolean contract, with a round-trip regression test. Expected visuals were not rewritten to conceal a renderer change.

The original benchmark process returned 1: its old source-FPS equality check rejected the pre-existing 24-to-30 FPS dynamic render behavior on the dying-father clip, and its loaded version lacked the bare-CLI success field. Independent revalidation of all eight outputs plus CLI checks dimensions, duration, audio and container parsing with the existing production validator. The runner now uses that same validator and explicit success/error exit status. Its stale frame-extraction helper invocation was repaired and sample frames successfully extracted for all eight outputs. The entire expensive benchmark was not rerun after harness-only corrections.

The real ASR, alignment, vision, layout and renderer ran with cached offline model assets. Ollama was unavailable; contextual planning used its existing deterministic fallback on all clips. Successful live model treatments/review are UNVERIFIED. Low-confidence alignment and model-loading warnings remain explicit. No model downloads or dependency changes were introduced.

Local evidence: `.tmp/cleanup-baseline-tests.txt`, `.tmp/cleanup-final-tests.txt`, `.tmp/cleanup-startup-tests.txt`, `.tmp/cleanup-style-final.txt`, `.tmp/cleanup-last-checks.txt`, `.tmp/cleanup-http-check.txt`, `.tmp/cleanup-export-check.txt`, `.tmp/cleanup-canonical-benchmark.txt`, `.tmp/cleanup-isolated-visual.txt`; generated summaries live under `benchmarks/generated/` and `outputs/canonical_benchmark/` and are ignored.

## Template visual regression

| Template | Cleanup-only portrait/landscape sample status |
|---|---|
| `inline_accent` | UNCHANGED |
| `serif_rail` | UNCHANGED |
| `stacked_condensed` | UNCHANGED |
| `handwritten_hero` | UNCHANGED |
| `redline_kinetic` | UNCHANGED |
| `monochrome_microtype` | UNCHANGED |
| `normal-subtitle` | UNCHANGED |

All 14 cases also passed production replay/state checks and media encoding. Before frames were captured before concurrent margin work. In the combined checkout, the serif-rail landscape sample changed because of the authorized margin edit; this is INTENTIONALLY CHANGED by that separate work. Cleanup-only comparison used an isolated copy of source with only the original margin file restored there. These fixed-placement samples do not exercise the concurrent subject-reading-zone route. The shared checkout retains those edits. Representative fixed-speech samples establish measured equivalence, not exhaustive visual approval of every long caption; full combined-margin/subject-placement visual review is UNVERIFIED.

## Deferred migrations

1. **Chunker consolidation:** both remain. The same reconstructed canonical timed words produce different caption texts/timing boundaries for all eight clips. `pipeline.py` selects phrase-aware chunking when configured, otherwise the greedy implementation; tests and comparison tools call both. Deleting either or changing the default would alter production segmentation. Keep `phrase_aware_chunking` and the internal filename until a separately approved behavior migration.

| Dedicated clip | Greedy captions | Phrase-aware captions |
|---|---:|---:|
| asus_product_tech | 30 | 28 |
| breaking_habits_neural_trick_clip | 82 | 81 |
| dying_father_promise_story_clip | 34 | 30 |
| how_to_speak_better_clip | 47 | 46 |
| psychology_of_discipline_clip | 50 | 46 |
| smriti_mandhana_emotions_interview_clip | 46 | 45 |
| tom_holland_social_anxiety_01 | 32 | 29 |
| you_are_not_lazy_motivation_clip | 87 | 85 |

2. **Placement consolidation:** `legacy` remains the default; `spatiotemporal` is pending acceptance. Structural/invariant tests and the canonical default benchmark do not prove all-clip comparative acceptance. Portrait/landscape comparison results are recorded below when available. Promotion still requires cross-video face safety, subject proximity, empty-space use, temporal stability, containment and certified fallback. No protective fallback was deleted.

3. **Preset compatibility data:** old preset definitions still construct current template defaults and support low-level compatibility tests. Product catalog/CLI no longer expose them. Materialize inherited current values and migrate old saved-artifact loading to an explicit boundary before deleting that table. The `auto_template` compatibility argument remains; it does not implement Auto Designer.

4. **Renderer/config compatibility:** `style_v1/style_v2/style_v3` snapshots and internal classic/editorial/polished capability branches remain. Duplicate naming APIs and product selectors are gone. Deeper deletion requires old unsealed replay/output-equivalence fixtures; sealed execution replay remains authoritative.

5. **Benchmark compatibility tooling:** retained helpers still accept some historical metadata/output names and internal version flags. Dedicated inputs are mandatory for new work; retired default datasets were not run. Dataset migration is deferred rather than inventing labels for different footage. Old generated-output placeholders are removed; their locations remain ignored while consumers migrate.

## Renamed or removed symbols and configuration

| Old | Replacement/outcome |
|---|---|
| `StyleVersion` | Removed; `CaptionStyleMode` capability enum |
| `select_style_version` | `select_caption_style_mode` |
| `StyleBehavior.version` | `StyleBehavior.mode` |
| `is_v1`, `is_v2`, `is_v3` | `is_editorial`, `is_polished`, `is_dynamic` |
| `StyleV1Definition`, `StyleV2Definition`, `StyleV3Definition` | `EditorialStyleDefinition`, `PolishedStyleDefinition`, `DynamicStyleDefinition` |
| `MAGIC_HOUR_STYLE_V1/V2/V3` | `EDITORIAL_STYLE_DEFAULTS`, `POLISHED_STYLE_DEFAULTS`, `DYNAMIC_STYLE_DEFAULTS` |
| `resolve_style_v1/v2/v3_config` | `resolve_editorial_style`, `resolve_polished_style`, `resolve_dynamic_style` |
| `legacy_style_identifier` | `renderer_mode_identifier` (semantic value) |
| `PipelineDiagnostics.renderer_style_version` | `renderer_mode` |
| `CaptionStyleMode._missing_`, `LEGACY_STYLE_MODES`, `LEGACY_STYLE_IDENTIFIERS` | Removed; historical enum strings rejected |
| `PipelineConfig.design_system_evaluation` | Removed with evaluator-only orchestration |
| `StyleSelector.select` | Direct `resolve_style_profile` |
| `TEMPLATE_ALIASES` | Removed; retired IDs use safe fallback programmatically and CLI rejects them |
| CLI `--style`, `style_version`, `effective_style_version` | Removed; production dynamic capabilities resolved internally |
| Internal `is_creative_v3_production` | `is_creative_production` |
| Studio `creative_v2`, `standard_v3` | `creative`, `normal`, mapped to explicit subtitle mode |

API migration is intentional: external source imports must use the canonical paths below; clients must use current template IDs/product modes. Persisted execution/config booleans are retained. Removed subsystem functions/classes are enumerated by their exact deleted source files below.

Removed template aliases: `clean-editorial → serif_rail`, `podcast-short-clean → inline_accent`, `cinematic-minimal → monochrome_microtype`, `social-punch → redline_kinetic`, `tech-premium → handwritten_hero`, `educational-focus → stacked_condensed`. Callers now supply the current ID directly. Retired explicit IDs fall back to Normal through the resolver; the CLI rejects them.

## Removed compatibility import paths

| Removed path | Canonical destination (or retired subsystem) |
|---|---|
| `src.models` | `src.core.models` |
| `src.pipeline_support` | `src.core.pipeline_support` |
| `src.layout` | `src._4_layout.layout` |
| `src.caption_composition` | `src._4_layout.caption_composition` |
| `src.renderer` | `src._5_render.renderer` |
| `src.caption_style_presets` | `src._3_creative.style.caption_style_presets` |
| `src.presets` | `src._3_creative.style.presets` |
| `src.styles` | `src._3_creative.style.styles` |
| `src.style_library` | `src._3_creative.style.style_library` |
| `src.style_profiles` | `src._3_creative.style.style_profiles` |
| `src.style_resolver` | `src._3_creative.style.style_resolver` |
| `src.style_selector` | `src._3_creative.style.style_selector` (retired subsystem) |
| `src.template_registry` | `src._3_creative.style.template_registry` |
| `src.podcast_short_form` | `src._3_creative.style.podcast_short_form` (retired subsystem) |
| `src.display_text` | `src._3_creative.typography.display_text` |
| `src.font_profiles` | `src._3_creative.typography.font_profiles` |
| `src.typography` | `src._3_creative.typography.typography` |
| `src.creative_profile` | `src._3_creative.semantics.creative_profile` |
| `src.semantic_rules` | `src._3_creative.semantics.semantic_rules` |
| `src.caption_analysis` | `src._3_creative.planning.caption_analysis` |
| `src.creative_director` | `src._3_creative.planning.caption_treatment_director` |
| `src.caption_treatment_director` | `src._3_creative.planning.caption_treatment_director` |
| `src.creative_planning` | `src._3_creative.planning.creative_planning` |
| `src.palette_registry` | `src._3_creative.palette.palette_registry` |
| `src.placement` | `src._3_creative.placement.placement` |
| `src.placement_policy` | `src._3_creative.placement.placement_policy` |
| `src.podcast_placement` | `src._3_creative.placement.podcast_placement` |
| `src.occlusion` | `src._3_creative.placement.occlusion_policy` |
| `src.ffmpeg` | `src._0_media.ffmpeg` |
| `src.compositor` | `src._5_render.compositor` |
| `src.vision` | `src._1_understanding.vision` |
| `src.classification_evaluation` | `src._1_understanding.classification_evaluation` |
| `src.acronyms` | `src._2_speech.acronyms` |
| `src.chunking_rules` | `src._2_speech.chunking_rules` |
| `src.caption_chunker` | `src._2_speech.caption_chunker` |
| `src.caption_chunker_v2` | `src._2_speech.caption_chunker_v2` |
| `src.transcript_normalizer` | `src._2_speech.transcript_normalizer` |
| `src.pause_analyzer` | `src._2_speech.pause_analyzer` |
| `src.understanding` | `src._1_understanding` |
| `src.understanding.content_classification` | `src._1_understanding.content_classification` |
| `src.understanding.content_profile` | `src._1_understanding.content_profile` |
| `src.understanding.semantic_genre` | `src._1_understanding.semantic_genre` |
| `src.understanding.visual_genre` | `src._1_understanding.visual_genre` |
| `src.understanding.vision` | `src._1_understanding.vision` |
| `src.speech` | `src._2_speech` |
| `src.speech.alignment` | `src._2_speech.alignment` |
| `src.speech.transcription` | `src._2_speech.transcription` |
| `src.speech.prosody` | `src._2_speech.prosody` |
| `src.speech.prominence` | `src._2_speech.prominence` |
| `src.speech.acronyms` | `src._2_speech.acronyms` |
| `src.speech.chunking_rules` | `src._2_speech.chunking_rules` |
| `src.speech.caption_chunker` | `src._2_speech.caption_chunker` |
| `src.speech.caption_chunker_v2` | `src._2_speech.caption_chunker_v2` |
| `src.speech.transcript_normalizer` | `src._2_speech.transcript_normalizer` |
| `src.speech.pause_analyzer` | `src._2_speech.pause_analyzer` |
| `src.creative_planning.context` | `src._3_creative.planning.creative_planning.context` |
| `src.creative_planning.contracts` | `src._3_creative.planning.creative_planning.contracts` |
| `src.creative_planning.planner` | `src._3_creative.planning.creative_planning.planner` |
| `src.creative_planning.provider` | `src._3_creative.planning.creative_planning.provider` |
| `src.creative_planning.rendering` | `src._3_creative.planning.creative_planning.rendering` |
| `src.creative_planning.runtime` | `src._3_creative.planning.creative_planning.runtime` |

Root `src.__getattr__`, `_LEGACY_MODULE_MAP` and `sys.modules` alias injection are gone. The planning package keeps lazy exports for its existing public symbols to prevent import cycles; this is not a root architecture shim.

## Exact moved files (62)

| Before | After |
|---|---|
| `benchmarks/benchmark_manifest.json` | `benchmarks/manifests/production/canonical.json` |
| `benchmarks/competitor_caption_benchmark/ARCHITECTURE_NOTES.md` | `benchmarks/competitor/reviews/README.md` |
| `benchmarks/competitor_caption_benchmark/README.md` | `benchmarks/competitor/README.md` |
| `benchmarks/competitor_caption_benchmark/manifest.json` | `benchmarks/manifests/competitor/captions.json` |
| `benchmarks/competitor_caption_benchmark/review_template.json` | `benchmarks/competitor/reviews/template.json` |
| `benchmarks/content_classification_manifest.json` | `benchmarks/manifests/production/content_classification.json` |
| `benchmarks/inputs/genre_expansion/SOURCES.md` | `benchmarks/datasets/competitor/SOURCES.md` |
| `benchmarks/production_profiles/development_manifest.json` | `benchmarks/manifests/production/profiles.json` |
| `benchmarks/visual_classification_manifest.json` | `benchmarks/manifests/visual/classification.json` |
| `scripts/benchmark_asr_ark.py` | `scripts/benchmark/benchmark_asr_ark.py` |
| `scripts/benchmark_layer5_render.py` | `scripts/benchmark/benchmark_layer5_render.py` |
| `scripts/benchmark_utils.py` | `scripts/benchmark/utils.py` |
| `scripts/check_benchmark_environment.py` | `scripts/diagnostics/check_benchmark_environment.py` |
| `scripts/compare_chunkers.py` | `scripts/benchmark/compare_chunkers.py` |
| `scripts/create_caption_comparison.py` | `scripts/showcase/create_caption_comparison.py` |
| `scripts/creative_planning/replay_demo.py` | `scripts/showcase/replay_demo.py` |
| `scripts/diagnose_caption_lag.py` | `scripts/diagnostics/diagnose_caption_lag.py` |
| `scripts/diagnose_timing.py` | `scripts/diagnostics/diagnose_timing.py` |
| `scripts/evaluate_benchmarks.py` | `scripts/benchmark/evaluate_benchmarks.py` |
| `scripts/evaluate_caption_compositions.py` | `scripts/benchmark/evaluate_caption_compositions.py` |
| `scripts/evaluate_caption_style_presets.py` | `scripts/benchmark/evaluate_caption_style_presets.py` |
| `scripts/evaluate_caption_visuals.py` | `scripts/benchmark/evaluate_caption_visuals.py` |
| `scripts/evaluate_category_typography.py` | `scripts/benchmark/evaluate_category_typography.py` |
| `scripts/evaluate_competitor_captions.py` | `scripts/benchmark/evaluate_competitor_captions.py` |
| `scripts/evaluate_content_classification.py` | `scripts/benchmark/evaluate_content_classification.py` |
| `scripts/evaluate_glow_readability.py` | `scripts/benchmark/evaluate_glow_readability.py` |
| `scripts/evaluate_mvp_candidates.py` | `scripts/benchmark/evaluate_caption_candidates.py` |
| `scripts/evaluate_phrase_prominence.py` | `scripts/benchmark/evaluate_phrase_prominence.py` |
| `scripts/evaluate_phrase_visual_quality.py` | `scripts/benchmark/evaluate_phrase_visual_quality.py` |
| `scripts/evaluate_podcast_placement.py` | `scripts/benchmark/evaluate_podcast_placement.py` |
| `scripts/evaluate_podcast_speech.py` | `scripts/benchmark/evaluate_podcast_speech.py` |
| `scripts/evaluate_production_profiles.py` | `scripts/benchmark/evaluate_production_profiles.py` |
| `scripts/evaluate_production_speech_baseline.py` | `scripts/benchmark/evaluate_production_speech.py` |
| `scripts/evaluate_spatiotemporal_placement.py` | `scripts/benchmark/evaluate_spatiotemporal_placement.py` |
| `scripts/evaluate_visual_analysis_accuracy.py` | `scripts/benchmark/evaluate_visual_analysis_accuracy.py` |
| `scripts/evaluate_visual_classification.py` | `scripts/benchmark/evaluate_visual_classification.py` |
| `scripts/generate_baselines.py` | `scripts/benchmark/generate_reference_outputs.py` |
| `scripts/generate_font_profile_previews.py` | `scripts/showcase/generate_font_profile_previews.py` |
| `scripts/podcast_stability_evaluation.py` | `scripts/benchmark/podcast_stability_evaluation.py` |
| `scripts/preview_font_library.py` | `scripts/showcase/preview_font_library.py` |
| `scripts/register_font_library.py` | `scripts/maintenance/register_font_library.py` |
| `scripts/render_creative_comparison.py` | `scripts/showcase/render_creative_comparison.py` |
| `scripts/run_canonical_production_benchmark.py` | `scripts/benchmark/run_canonical_production_benchmark.py` |
| `scripts/run_founder_showcase.py` | `scripts/showcase/run_founder_showcase.py` |
| `scripts/verify_production_exports.py` | `scripts/diagnostics/verify_production_exports.py` |
| `scripts/verify_production_occupancy_pipeline.py` | `scripts/diagnostics/verify_production_occupancy_pipeline.py` |
| `scripts/verify_production_path.py` | `scripts/diagnostics/verify_production_path.py` |
| `scripts/verify_smriti_occupancy.py` | `scripts/diagnostics/verify_smriti_occupancy.py` |
| `scripts/verify_stage4_replay_gate.py` | `scripts/diagnostics/verify_replay_gate.py` |
| `tests/test_creative_director_v2.py` | `tests/test_caption_treatment_director.py` |
| `tests/test_creative_plan_cutover.py` | `tests/test_pipeline_plan_authority.py` |
| `tests/test_creative_plan_stage5_audit.py` | `tests/test_creative_plan_audit.py` |
| `tests/test_creative_v11.py` | `tests/test_creative_semantics.py` |
| `tests/test_motion_intelligence_stage3.py` | `tests/test_motion_intelligence.py` |
| `tests/test_phase3_placement.py` | `tests/test_placement.py` |
| `tests/test_phase4_occlusion.py` | `tests/test_occlusion.py` |
| `tests/test_phrase_chunker_v2.py` | `tests/test_phrase_chunking.py` |
| `tests/test_podcast_v1_1.py` | `tests/test_podcast_placement_stability.py` |
| `tests/test_podcast_v2.py` | `tests/test_speaker_relative_placement.py` |
| `tests/test_style_v1.py` | `tests/test_editorial_renderer.py` |
| `tests/test_style_v2.py` | `tests/test_polished_renderer.py` |
| `tests/test_style_v3.py` | `tests/test_dynamic_renderer.py` |

## Exact deleted files, excluding moves (138)

- `CODEBASE_AUDIT.md`
- `benchmarks/BENCHMARK_EXPANSION_PLAN.md`
- `benchmarks/STYLE_V2_REVIEW.md`
- `benchmarks/STYLE_V3_REVIEW.md`
- `benchmarks/STYLE_V3_ROBOTO_REVIEW.md`
- `benchmarks/baseline_outputs/.gitkeep`
- `benchmarks/competitor_caption_benchmark/comparisons/.gitkeep`
- `benchmarks/competitor_caption_benchmark/reports/.gitkeep`
- `benchmarks/competitor_outputs/.gitkeep`
- `benchmarks/day8_bucket_transcript.txt`
- `benchmarks/day8_mvp_manifest.json`
- `benchmarks/inputs/.gitkeep`
- `benchmarks/metadata/.gitkeep`
- `benchmarks/reference_designs/cinematic_kinetic_editorial/README.md`
- `benchmarks/reference_designs/cinematic_kinetic_editorial/f1_reference_annotation.json`
- `benchmarks/reference_designs/cinematic_kinetic_editorial/resolved_policy.json`
- `benchmarks/reports/.gitkeep`
- `benchmarks/reports/asr_benchmark_data/asr_benchmark_results.json`
- `benchmarks/reports/asr_benchmark_data/production_speech_baseline_evaluation.json`
- `benchmarks/reports/layer3_placement_data/debug_visualizations/asus_product_tech_cap_0_bottom-center-safe.jpg`
- `benchmarks/reports/layer3_placement_data/debug_visualizations/asus_product_tech_cap_13_bottom-center-safe.jpg`
- `benchmarks/reports/layer3_placement_data/debug_visualizations/podcast_interview_01_cap_0_bottom-center-safe.jpg`
- `benchmarks/reports/layer3_placement_data/debug_visualizations/podcast_interview_01_cap_0_lower-right.jpg`
- `benchmarks/reports/layer3_placement_data/debug_visualizations/podcast_interview_01_cap_15_bottom-center-safe.jpg`
- `benchmarks/reports/layer3_placement_data/debug_visualizations/podcast_interview_01_cap_15_lower-left.jpg`
- `benchmarks/reports/layer3_placement_data/debug_visualizations/tom_holland_social_anxiety_01_cap_0_bottom-center-safe.jpg`
- `benchmarks/reports/layer3_placement_data/debug_visualizations/tom_holland_social_anxiety_01_cap_12_bottom-center-safe.jpg`
- `benchmarks/reports/layer3_placement_data/editorial_compositing/asus_product_cutout.png`
- `benchmarks/reports/layer3_placement_data/editorial_compositing/asus_product_mask.png`
- `benchmarks/reports/layer3_placement_data/editorial_compositing/asus_product_outline.jpg`
- `benchmarks/reports/layer3_placement_data/editorial_compositing/asus_product_text_behind.jpg`
- `benchmarks/reports/layer3_placement_data/editorial_compositing/smriti_mandhana_cutout.png`
- `benchmarks/reports/layer3_placement_data/editorial_compositing/smriti_mandhana_mask.png`
- `benchmarks/reports/layer3_placement_data/editorial_compositing/smriti_mandhana_outline.jpg`
- `benchmarks/reports/layer3_placement_data/editorial_compositing/smriti_mandhana_text_behind.jpg`
- `benchmarks/reports/layer3_placement_data/editorial_compositing/tom_holland_cutout.png`
- `benchmarks/reports/layer3_placement_data/editorial_compositing/tom_holland_mask.png`
- `benchmarks/reports/layer3_placement_data/editorial_compositing/tom_holland_outline.jpg`
- `benchmarks/reports/layer3_placement_data/editorial_compositing/tom_holland_text_behind.jpg`
- `benchmarks/reports/layer3_placement_data/layer1_and_layer3_comprehensive_evaluation.json`
- `benchmarks/reports/layer3_placement_data/layer3_placement_evaluation.json`
- `benchmarks/reports/media/.gitkeep`
- `benchmarks/style_v3_outputs/.gitkeep`
- `benchmarks/veed_outputs/.gitkeep`
- `docs/CAPTION_STYLE_MODES.md`
- `docs/CAPTION_TEMPLATE_AUTHORITY.md`
- `docs/CREATIVE_ENGINE_ARCHITECTURE.md`
- `docs/DAY17_DESIGN_SYSTEM_EVALUATION.md`
- `docs/DAY32_PLAN_BOUNDARY.md`
- `docs/PHASE_0_OCCUPANCY_IMPLEMENTATION.md`
- `docs/PHASE_1A_ANALYSIS_CACHE.md`
- `docs/PHASE_1B_ANALYSIS_BUNDLE.md`
- `docs/README.md`
- `docs/SPATIOTEMPORAL_PLACEMENT_ARCHITECTURE.md`
- `docs/SYSTEM_ARCHITECTURE.md`
- `docs/assets/architecture_overview.png`
- `docs/assets/asus-caption-preview.gif`
- `docs/assets/creative-style-contact-sheet.png`
- `docs/assets/phase-01-baseline.jpg`
- `docs/assets/phase-02-v3.png`
- `docs/assets/phase-03-placement.jpg`
- `docs/assets/style-composer-emphasis.png`
- `docs/assets/typography-profiles-showcase.jpg`
- `docs/caption-design-refinement.md`
- `docs/creative-planning/README.md`
- `docs/podcast-placement-v1.md`
- `docs/podcast-short-form/README.md`
- `docs/subject-aware-palettes.md`
- `output/pdf/Day_27_Founder_Audit_Review_Proposal.docx`
- `output/pdf/Day_27_Founder_Audit_Review_Proposal.pdf`
- `output/pdf/Day_27_Founder_Audit_Review_Proposal.py`
- `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/01_veed_caption_output.png`
- `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/02_adobe_express_editor.png`
- `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/03_opusclip_project.png`
- `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/04_cueframe_behind_subject_output.png`
- `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/05_cueframe_editor_controls.png`
- `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/06_captik_editor_templates.png`
- `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/07_submagic_quick_presets.png`
- `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/08_magic_hour_tom_23_56.png`
- `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/09_veed_tom_23_56.png`
- `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/10_matched_magic_hour_veed_sequence.png`
- `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/11_current_magic_hour_flow.png`
- `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/12_proposed_caption_direction.png`
- `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/13_current_magic_hour_output_examples.png`
- `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/13_magic_hour_portrait_output.png`
- `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/14_magic_hour_interview_style_output.png`
- `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/15_magic_hour_industrial_output.png`
- `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/16_two_clip_magic_hour_veed_comparison.png`
- `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/17_current_auto_subtitle_generator_ui.png`
- `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/18_content_aware_ui_concept.png`
- `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/19_competitor_evidence_board.png`
- `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/20_current_vs_proposed_content_aware_ui.png`
- `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/21_content_aware_product_architecture.png`
- `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/22_page14_detailed_product_flow.png`
- `output/pdf/README_Day_27_Founder_Report.md`
- `outputs/font_profile_preview/bold-display-sans.png`
- `outputs/font_profile_preview/cinematic-serif.png`
- `outputs/font_profile_preview/clean-ui-sans.png`
- `outputs/font_profile_preview/condensed-display.png`
- `outputs/font_profile_preview/creator-social.png`
- `outputs/font_profile_preview/editorial-sans.png`
- `outputs/font_profile_preview/editorial-serif.png`
- `outputs/font_profile_preview/elegant-serif.png`
- `outputs/font_profile_preview/futuristic-display.png`
- `outputs/font_profile_preview/geometric-tech.png`
- `outputs/font_profile_preview/handwritten-accent.png`
- `outputs/font_profile_preview/heavy-impact.png`
- `outputs/font_profile_preview/humanist-sans.png`
- `outputs/font_profile_preview/luxury-display.png`
- `outputs/font_profile_preview/modern-grotesk.png`
- `outputs/font_profile_preview/playful-rounded.png`
- `outputs/font_profile_preview/script-elegant.png`
- `outputs/font_profile_preview/sport-display.png`
- `scripts/evaluate_creative_planning_v2.py`
- `scripts/evaluate_design_system.py`
- `scripts/evaluate_podcast_placement_v2.py`
- `scripts/generate_v2_visual_previews.py`
- `scripts/podcast_short_form/review.py`
- `scripts/podcast_short_form/showcase.py`
- `scripts/render_podcast_v2_video.py`
- `src/_3_creative/design_systems/__init__.py`
- `src/_3_creative/design_systems/contracts.py`
- `src/_3_creative/design_systems/resolver.py`
- `src/_3_creative/style/podcast_short_form.py`
- `src/_3_creative/style/style_selector.py`
- `src/_4_layout/design_system_layout.py`
- `src/acronyms.py`
- `src/caption_chunker.py`
- `src/caption_chunker_v2.py`
- `src/chunking_rules.py`
- `src/classification_evaluation.py`
- `src/core/design_system_execution.py`
- `src/pause_analyzer.py`
- `src/podcast_short_form.py`
- `src/transcript_normalizer.py`
- `src/vision.py`
- `tests/test_design_systems.py`
- `tests/test_podcast_short_form.py`

## Obsolete tests removed or replaced

Deleted complete test files (retired implementation only):

- `tests/test_design_systems.py`
- `tests/test_podcast_short_form.py`

Exact removed/replaced test function names in retained or renamed test files:

- `tests/test_content_classification.py::test_cli_explicit_style_overrides_automatic_v3_default` → removed or replaced in `tests/test_content_classification.py`; preserve current contract, retire obsolete selector/subsystem assertion.
- `tests/test_creative_plan_cutover.py::test_short_editorial_compatibility` → removed or replaced in `tests/test_pipeline_plan_authority.py`; preserve current contract, retire obsolete selector/subsystem assertion.
- `tests/test_production_configuration.py::test_explicit_legacy_styles_run_deterministic_requested_style` → removed or replaced in `tests/test_production_configuration.py`; preserve current contract, retire obsolete selector/subsystem assertion.
- `tests/test_production_configuration.py::test_explicit_legacy_styles_with_explicit_ai_creative_rejected` → removed or replaced in `tests/test_production_configuration.py`; preserve current contract, retire obsolete selector/subsystem assertion.
- `tests/test_style_profiles.py::test_style_selector_reuses_existing_category_profiles` → removed or replaced in `tests/test_style_profiles.py`; preserve current contract, retire obsolete selector/subsystem assertion.
- `tests/test_style_resolution.py::test_deprecated_version_enum_retains_legacy_values` → removed or replaced in `tests/test_style_resolution.py`; preserve current contract, retire obsolete selector/subsystem assertion.
- `tests/test_style_resolution.py::test_semantic_modes_are_canonical_and_legacy_strings_still_parse` → removed or replaced in `tests/test_style_resolution.py`; preserve current contract, retire obsolete selector/subsystem assertion.
- `tests/test_style_v1.py::test_resolve_style_v1_config_responsive_properties` → removed or replaced in `tests/test_editorial_renderer.py`; preserve current contract, retire obsolete selector/subsystem assertion.
- `tests/test_template_registry.py::test_legacy_alias_has_one_canonical_identity` → removed or replaced in `tests/test_template_registry.py`; preserve current contract, retire obsolete selector/subsystem assertion.
- `tests/test_typography_architecture.py::test_duration_alone_does_not_override_style_family` → removed or replaced in `tests/test_typography_architecture.py`; preserve current contract, retire obsolete selector/subsystem assertion.
- `tests/test_typography_architecture.py::test_short_talking_head_not_hijacked_by_podcast_editorial` → removed or replaced in `tests/test_typography_architecture.py`; preserve current contract, retire obsolete selector/subsystem assertion.
- `tests/test_web_server.py::test_creative_v2_uses_profile_routing_without_free_form_planner` → removed or replaced in `tests/test_web_server.py`; preserve current contract, retire obsolete selector/subsystem assertion.
- `tests/test_web_server.py::test_manual_preset_overrides_creative_v2_auto_template` → removed or replaced in `tests/test_web_server.py`; preserve current contract, retire obsolete selector/subsystem assertion.
- `tests/test_web_server.py::test_standard_v3_does_not_enable_profile_routing` → removed or replaced in `tests/test_web_server.py`; preserve current contract, retire obsolete selector/subsystem assertion.

Current renderer, placement, typography, containment, occupancy and replay tests were retained; version-oriented files were renamed rather than discarded. Added fresh-process import/catalog tests and a NumPy-boolean serialization regression. Concurrent `test_manual_design_margins.py` belongs to the preserved margin work.

## New files

- `benchmarks/datasets/canonical/.gitkeep`
- `benchmarks/datasets/competitor/.gitkeep`
- `benchmarks/evaluations/captions/.gitkeep`
- `benchmarks/evaluations/placement/.gitkeep`
- `benchmarks/evaluations/speech/.gitkeep`
- `benchmarks/evaluations/visual/.gitkeep`
- `benchmarks/generated/.gitkeep`
- `benchmarks/manifests/placement/.gitkeep`
- `benchmarks/manifests/speech/.gitkeep`
- `docs/ARCHITECTURE.md`
- `docs/BENCHMARKING.md`
- `docs/PLACEMENT.md`
- `docs/REPOSITORY_CLEANUP_AUDIT.md`
- `docs/REPOSITORY_CLEANUP_RESULTS.md`
- `docs/TEMPLATES.md`
- `scripts/benchmark/__init__.py`
- `scripts/diagnostics/__init__.py`
- `scripts/diagnostics/audit_chunkers.py`
- `scripts/diagnostics/template_smoke.py`
- `scripts/maintenance/__init__.py`
- `scripts/showcase/__init__.py`
- `tests/test_manual_design_margins.py`
- `tests/test_package_imports.py`

## Current repository tree

```text
magic-hour-intern/
  assets/                 bundled fonts/licenses, required detector, local dedicated media
  benchmarks/
    datasets/{canonical,competitor}/
    manifests/{production,speech,placement,visual,competitor}/
    evaluations/{captions,placement,speech,visual}/
    competitor/reviews/
    generated/            ignored output; intentional .gitkeep only
  docs/                   audit, results, architecture, templates, benchmarking, placement, fonts
  scripts/
    benchmark/
    diagnostics/
    maintenance/
    showcase/
    run_web.py
  src/
    _0_media/
    _1_understanding/
    _2_speech/
    _3_creative/
    _4_layout/
    _5_render/
    core/
    qa/                   retained quality metrics
    cli.py
    pipeline.py
    __init__.py
    __main__.py
  tests/
  web/
  pyproject.toml
  requirements.txt
  README.md
```

The numbered layers are unchanged. Empty filesystem directories from old tooling can remain locally; they contain no proposed tracked output.

## Current production flow

```mermaid
flowchart TD
  E[CLI / Python / Studio] --> P[Pipeline orchestration]
  P --> M[Layer 0: probe and extract]
  M --> S[Layer 2: speech / alignment / chunking]
  M --> V[Layer 1: visual evidence / occupancy]
  S --> C[Layer 3: mode / template / treatment / placement]
  V --> C
  C --> L[Layer 4: measurement / containment / approved states]
  L --> A[Seal CreativePlan authority]
  A --> R[Replay approved execution]
  R --> O[Layer 5: deterministic render / export validation]
```

Runtime dependency needs interleave understanding and speech; numeric layer names define ownership. [ARCHITECTURE.md](ARCHITECTURE.md) documents current modes and boundaries. Replay cannot rerun planning or mutate approved geometry.

## Archive and script classification

External archive: `D:\magic-hour-intern-cleanup-archive\2026-10-05`. Initial organization ledger archived 88 files with byte/hash verification before unlinking; later historical documentation is also retained there. Git history retains deleted source. Generated assets were not moved into a tracked archive folder.

| Script location | Classification |
|---|---|
| `scripts/benchmark/` | Active evaluation or retained metadata compatibility tooling |
| `scripts/diagnostics/` | Diagnostics, startup/occupancy/replay verification, smoke/chunker audit |
| `scripts/maintenance/` | Font library maintenance |
| `scripts/showcase/` | Production-backed showcase/preview |
| `scripts/run_web.py` | Active Studio launcher |
| Deleted podcast-v2/contextual-v2 scripts | Historical one-off tooling; archived/removed |

The exact old/new script paths are in the move list; the deleted list records every removed helper. No separate styling or subtitle renderer was introduced.

## Suggested logical commits

The working tree is intentionally unstaged. Prepare commits only after checking their focused state; dependencies between import removals and consumer migrations must stay together. Keep concurrent margin work in its own user-owned commit.

1. `refactor(imports): remove root compatibility paths and fix import cycles`
2. `refactor(styles): replace generation naming and product selectors`
3. `refactor(creative): remove evaluation-only design systems`
4. `refactor(podcast): remove retired short-form renderer`
5. `refactor(templates): expose current template catalog only`
6. `chore(tooling): organize benchmark manifests and scripts`
7. `fix(plans): serialize numpy geometry booleans`
8. `test: preserve current coverage and add import/replay diagnostics`
9. `docs: consolidate architecture and record cleanup evidence`
10. `chore(repo): archive generated artifacts and tighten ignores`

## Git status

Snapshot includes the preserved concurrent margin work. Git reports moves as delete/new until staged.

```text
M .gitignore
 D CODEBASE_AUDIT.md
 M README.md
 D benchmarks/BENCHMARK_EXPANSION_PLAN.md
 D benchmarks/STYLE_V2_REVIEW.md
 D benchmarks/STYLE_V3_REVIEW.md
 D benchmarks/STYLE_V3_ROBOTO_REVIEW.md
 D benchmarks/baseline_outputs/.gitkeep
 D benchmarks/benchmark_manifest.json
 D benchmarks/competitor_caption_benchmark/ARCHITECTURE_NOTES.md
 D benchmarks/competitor_caption_benchmark/README.md
 D benchmarks/competitor_caption_benchmark/comparisons/.gitkeep
 D benchmarks/competitor_caption_benchmark/manifest.json
 D benchmarks/competitor_caption_benchmark/reports/.gitkeep
 D benchmarks/competitor_caption_benchmark/review_template.json
 D benchmarks/competitor_outputs/.gitkeep
 D benchmarks/content_classification_manifest.json
 D benchmarks/day8_bucket_transcript.txt
 D benchmarks/day8_mvp_manifest.json
 D benchmarks/inputs/.gitkeep
 D benchmarks/inputs/genre_expansion/SOURCES.md
 D benchmarks/metadata/.gitkeep
 D benchmarks/production_profiles/development_manifest.json
 D benchmarks/reference_designs/cinematic_kinetic_editorial/README.md
 D benchmarks/reference_designs/cinematic_kinetic_editorial/f1_reference_annotation.json
 D benchmarks/reference_designs/cinematic_kinetic_editorial/resolved_policy.json
 D benchmarks/reports/.gitkeep
 D benchmarks/reports/asr_benchmark_data/asr_benchmark_results.json
 D benchmarks/reports/asr_benchmark_data/production_speech_baseline_evaluation.json
 D benchmarks/reports/layer3_placement_data/debug_visualizations/asus_product_tech_cap_0_bottom-center-safe.jpg
 D benchmarks/reports/layer3_placement_data/debug_visualizations/asus_product_tech_cap_13_bottom-center-safe.jpg
 D benchmarks/reports/layer3_placement_data/debug_visualizations/podcast_interview_01_cap_0_bottom-center-safe.jpg
 D benchmarks/reports/layer3_placement_data/debug_visualizations/podcast_interview_01_cap_0_lower-right.jpg
 D benchmarks/reports/layer3_placement_data/debug_visualizations/podcast_interview_01_cap_15_bottom-center-safe.jpg
 D benchmarks/reports/layer3_placement_data/debug_visualizations/podcast_interview_01_cap_15_lower-left.jpg
 D benchmarks/reports/layer3_placement_data/debug_visualizations/tom_holland_social_anxiety_01_cap_0_bottom-center-safe.jpg
 D benchmarks/reports/layer3_placement_data/debug_visualizations/tom_holland_social_anxiety_01_cap_12_bottom-center-safe.jpg
 D benchmarks/reports/layer3_placement_data/editorial_compositing/asus_product_cutout.png
 D benchmarks/reports/layer3_placement_data/editorial_compositing/asus_product_mask.png
 D benchmarks/reports/layer3_placement_data/editorial_compositing/asus_product_outline.jpg
 D benchmarks/reports/layer3_placement_data/editorial_compositing/asus_product_text_behind.jpg
 D benchmarks/reports/layer3_placement_data/editorial_compositing/smriti_mandhana_cutout.png
 D benchmarks/reports/layer3_placement_data/editorial_compositing/smriti_mandhana_mask.png
 D benchmarks/reports/layer3_placement_data/editorial_compositing/smriti_mandhana_outline.jpg
 D benchmarks/reports/layer3_placement_data/editorial_compositing/smriti_mandhana_text_behind.jpg
 D benchmarks/reports/layer3_placement_data/editorial_compositing/tom_holland_cutout.png
 D benchmarks/reports/layer3_placement_data/editorial_compositing/tom_holland_mask.png
 D benchmarks/reports/layer3_placement_data/editorial_compositing/tom_holland_outline.jpg
 D benchmarks/reports/layer3_placement_data/editorial_compositing/tom_holland_text_behind.jpg
 D benchmarks/reports/layer3_placement_data/layer1_and_layer3_comprehensive_evaluation.json
 D benchmarks/reports/layer3_placement_data/layer3_placement_evaluation.json
 D benchmarks/reports/media/.gitkeep
 D benchmarks/style_v3_outputs/.gitkeep
 D benchmarks/veed_outputs/.gitkeep
 D benchmarks/visual_classification_manifest.json
 D docs/CAPTION_STYLE_MODES.md
 D docs/CAPTION_TEMPLATE_AUTHORITY.md
 D docs/CREATIVE_ENGINE_ARCHITECTURE.md
 D docs/DAY17_DESIGN_SYSTEM_EVALUATION.md
 D docs/DAY32_PLAN_BOUNDARY.md
 M docs/FONT_LIBRARY.md
 D docs/PHASE_0_OCCUPANCY_IMPLEMENTATION.md
 D docs/PHASE_1A_ANALYSIS_CACHE.md
 D docs/PHASE_1B_ANALYSIS_BUNDLE.md
 D docs/README.md
 D docs/SPATIOTEMPORAL_PLACEMENT_ARCHITECTURE.md
 D docs/SYSTEM_ARCHITECTURE.md
 D docs/assets/architecture_overview.png
 D docs/assets/asus-caption-preview.gif
 D docs/assets/creative-style-contact-sheet.png
 D docs/assets/phase-01-baseline.jpg
 D docs/assets/phase-02-v3.png
 D docs/assets/phase-03-placement.jpg
 D docs/assets/style-composer-emphasis.png
 D docs/assets/typography-profiles-showcase.jpg
 D docs/caption-design-refinement.md
 D docs/creative-planning/README.md
 D docs/podcast-placement-v1.md
 D docs/podcast-short-form/README.md
 D docs/subject-aware-palettes.md
 D output/pdf/Day_27_Founder_Audit_Review_Proposal.docx
 D output/pdf/Day_27_Founder_Audit_Review_Proposal.pdf
 D output/pdf/Day_27_Founder_Audit_Review_Proposal.py
 D output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/01_veed_caption_output.png
 D output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/02_adobe_express_editor.png
 D output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/03_opusclip_project.png
 D output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/04_cueframe_behind_subject_output.png
 D output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/05_cueframe_editor_controls.png
 D output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/06_captik_editor_templates.png
 D output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/07_submagic_quick_presets.png
 D output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/08_magic_hour_tom_23_56.png
 D output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/09_veed_tom_23_56.png
 D output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/10_matched_magic_hour_veed_sequence.png
 D output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/11_current_magic_hour_flow.png
 D output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/12_proposed_caption_direction.png
 D output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/13_current_magic_hour_output_examples.png
 D output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/13_magic_hour_portrait_output.png
 D output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/14_magic_hour_interview_style_output.png
 D output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/15_magic_hour_industrial_output.png
 D output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/16_two_clip_magic_hour_veed_comparison.png
 D output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/17_current_auto_subtitle_generator_ui.png
 D output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/18_content_aware_ui_concept.png
 D output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/19_competitor_evidence_board.png
 D output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/20_current_vs_proposed_content_aware_ui.png
 D output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/21_content_aware_product_architecture.png
 D output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/22_page14_detailed_product_flow.png
 D output/pdf/README_Day_27_Founder_Report.md
 D outputs/font_profile_preview/bold-display-sans.png
 D outputs/font_profile_preview/cinematic-serif.png
 D outputs/font_profile_preview/clean-ui-sans.png
 D outputs/font_profile_preview/condensed-display.png
 D outputs/font_profile_preview/creator-social.png
 D outputs/font_profile_preview/editorial-sans.png
 D outputs/font_profile_preview/editorial-serif.png
 D outputs/font_profile_preview/elegant-serif.png
 D outputs/font_profile_preview/futuristic-display.png
 D outputs/font_profile_preview/geometric-tech.png
 D outputs/font_profile_preview/handwritten-accent.png
 D outputs/font_profile_preview/heavy-impact.png
 D outputs/font_profile_preview/humanist-sans.png
 D outputs/font_profile_preview/luxury-display.png
 D outputs/font_profile_preview/modern-grotesk.png
 D outputs/font_profile_preview/playful-rounded.png
 D outputs/font_profile_preview/script-elegant.png
 D outputs/font_profile_preview/sport-display.png
 D scripts/benchmark_asr_ark.py
 D scripts/benchmark_layer5_render.py
 D scripts/benchmark_utils.py
 D scripts/check_benchmark_environment.py
 D scripts/compare_chunkers.py
 D scripts/create_caption_comparison.py
 D scripts/creative_planning/replay_demo.py
 D scripts/diagnose_caption_lag.py
 D scripts/diagnose_timing.py
 D scripts/evaluate_benchmarks.py
 D scripts/evaluate_caption_compositions.py
 D scripts/evaluate_caption_style_presets.py
 D scripts/evaluate_caption_visuals.py
 D scripts/evaluate_category_typography.py
 D scripts/evaluate_competitor_captions.py
 D scripts/evaluate_content_classification.py
 D scripts/evaluate_creative_planning_v2.py
 D scripts/evaluate_design_system.py
 D scripts/evaluate_glow_readability.py
 D scripts/evaluate_mvp_candidates.py
 D scripts/evaluate_phrase_prominence.py
 D scripts/evaluate_phrase_visual_quality.py
 D scripts/evaluate_podcast_placement.py
 D scripts/evaluate_podcast_placement_v2.py
 D scripts/evaluate_podcast_speech.py
 D scripts/evaluate_production_profiles.py
 D scripts/evaluate_production_speech_baseline.py
 D scripts/evaluate_spatiotemporal_placement.py
 D scripts/evaluate_visual_analysis_accuracy.py
 D scripts/evaluate_visual_classification.py
 D scripts/generate_baselines.py
 D scripts/generate_font_profile_previews.py
 D scripts/generate_v2_visual_previews.py
 D scripts/podcast_short_form/review.py
 D scripts/podcast_short_form/showcase.py
 D scripts/podcast_stability_evaluation.py
 D scripts/preview_font_library.py
 D scripts/register_font_library.py
 D scripts/render_creative_comparison.py
 D scripts/render_podcast_v2_video.py
 D scripts/run_canonical_production_benchmark.py
 D scripts/run_founder_showcase.py
 M scripts/run_web.py
 D scripts/verify_production_exports.py
 D scripts/verify_production_occupancy_pipeline.py
 D scripts/verify_production_path.py
 D scripts/verify_smriti_occupancy.py
 D scripts/verify_stage4_replay_gate.py
 M src/_0_media/__init__.py
 M src/_1_understanding/__init__.py
 M src/_1_understanding/analysis_bundle.py
 M src/_1_understanding/chromatic_profile.py
 M src/_1_understanding/occupancy/__init__.py
 M src/_1_understanding/occupancy/detectors/__init__.py
 M src/_1_understanding/occupancy/detectors/persistent_overlay.py
 M src/_1_understanding/occupancy/detectors/source_text.py
 M src/_1_understanding/occupancy/detectors/transient_card.py
 M src/_1_understanding/occupancy/registry.py
 M src/_1_understanding/occupancy/track.py
 M src/_1_understanding/visual_genre.py
 M src/_2_speech/__init__.py
 M src/_2_speech/alignment.py
 M src/_2_speech/canonical_speech.py
 M src/_2_speech/prosody.py
 M src/_2_speech/transcription.py
 M src/_3_creative/__init__.py
 M src/_3_creative/creative_context.py
 M src/_3_creative/creative_plan_io.py
 D src/_3_creative/design_systems/__init__.py
 D src/_3_creative/design_systems/contracts.py
 D src/_3_creative/design_systems/resolver.py
 M src/_3_creative/motion/__init__.py
 M src/_3_creative/motion/motion_sequence_plan.py
 M src/_3_creative/motion/motion_style_plan.py
 M src/_3_creative/palette/subject_palette.py
 M src/_3_creative/placement/candidates.py
 M src/_3_creative/placement/compatibility.py
 M src/_3_creative/placement/constraints.py
 M src/_3_creative/placement/contracts.py
 M src/_3_creative/placement/display_intervals.py
 M src/_3_creative/placement/engine.py
 M src/_3_creative/placement/intent.py
 M src/_3_creative/placement/occlusion_policy.py
 M src/_3_creative/placement/placement.py
 M src/_3_creative/placement/placement_policy.py
 M src/_3_creative/placement/podcast_placement.py
 M src/_3_creative/placement/scene.py
 M src/_3_creative/placement/scoring.py
 M src/_3_creative/placement/temporal.py
 M src/_3_creative/planning/__init__.py
 M src/_3_creative/planning/caption_treatment_director.py
 M src/_3_creative/planning/creative_planning/rendering.py
 M src/_3_creative/planning/creative_planning/runtime.py
 M src/_3_creative/semantics/creative_profile.py
 M src/_3_creative/style/__init__.py
 M src/_3_creative/style/handwritten_treatments.py
 D src/_3_creative/style/podcast_short_form.py
 M src/_3_creative/style/redline_treatments.py
 M src/_3_creative/style/serif_occlusion.py
 M src/_3_creative/style/serif_subject.py
 M src/_3_creative/style/style_profiles.py
 M src/_3_creative/style/style_resolver.py
 D src/_3_creative/style/style_selector.py
 M src/_3_creative/style/styles.py
 M src/_3_creative/style/template_adaptation.py
 M src/_3_creative/style/template_registry.py
 M src/_3_creative/style/visual_style_plan.py
 M src/_4_layout/__init__.py
 D src/_4_layout/design_system_layout.py
 M src/_4_layout/layout.py
 M src/__init__.py
 D src/acronyms.py
 D src/caption_chunker.py
 D src/caption_chunker_v2.py
 D src/chunking_rules.py
 D src/classification_evaluation.py
 M src/cli.py
 M src/core/contracts.py
 D src/core/design_system_execution.py
 M src/core/models.py
 M src/core/pipeline_support.py
 D src/pause_analyzer.py
 M src/pipeline.py
 D src/podcast_short_form.py
 M src/qa/__init__.py
 M src/qa/metrics.py
 D src/transcript_normalizer.py
 D src/vision.py
 M tests/conftest.py
 M tests/speech/test_prominence.py
 M tests/test_acoustic_timing.py
 M tests/test_adaptive_placement.py
 M tests/test_analysis_bundle.py
 M tests/test_analysis_cache.py
 M tests/test_audit_fixes.py
 M tests/test_benchmarks.py
 M tests/test_canonical_speech.py
 M tests/test_caption_comparison.py
 M tests/test_caption_design_refinement.py
 M tests/test_caption_intelligence.py
 M tests/test_caption_style_presets.py
 M tests/test_caption_visual_evaluation.py
 M tests/test_classification_evaluation.py
 M tests/test_content_classification.py
 M tests/test_content_format_routing.py
 M tests/test_content_profile.py
 M tests/test_contrast_policy_enforcement.py
 M tests/test_creative_context.py
 D tests/test_creative_director_v2.py
 M tests/test_creative_plan_compiler.py
 M tests/test_creative_plan_contract.py
 D tests/test_creative_plan_cutover.py
 M tests/test_creative_plan_io.py
 M tests/test_creative_plan_replay.py
 D tests/test_creative_plan_stage5_audit.py
 M tests/test_creative_planning.py
 M tests/test_creative_production.py
 D tests/test_creative_v11.py
 M tests/test_cut_tail_trimming.py
 D tests/test_design_systems.py
 M tests/test_handwritten_hero.py
 M tests/test_headline_alpha.py
 M tests/test_layer5_render.py
 M tests/test_monochrome_microtype.py
 D tests/test_motion_intelligence_stage3.py
 M tests/test_motion_sequence_planner.py
 M tests/test_motion_style_plan.py
 M tests/test_occupancy_track.py
 M tests/test_palette_registry.py
 D tests/test_phase3_placement.py
 D tests/test_phase4_occlusion.py
 D tests/test_phrase_chunker_v2.py
 M tests/test_pipeline.py
 M tests/test_pipeline_integration.py
 M tests/test_pipeline_visual_palette_flow.py
 M tests/test_placement_compatibility.py
 M tests/test_placement_contracts.py
 M tests/test_placement_evaluation.py
 M tests/test_placement_policy.py
 M tests/test_placement_temporal.py
 M tests/test_podcast_placement.py
 D tests/test_podcast_short_form.py
 M tests/test_podcast_speech_evaluation.py
 D tests/test_podcast_v1_1.py
 D tests/test_podcast_v2.py
 M tests/test_production_configuration.py
 M tests/test_production_path_audit.py
 M tests/test_production_profile_evaluation.py
 M tests/test_redline_kinetic.py
 M tests/test_regressions.py
 M tests/test_renderer_semantic_purity.py
 M tests/test_semantic_genre.py
 M tests/test_semantic_safe_reveal.py
 M tests/test_serif_headline_blocks.py
 M tests/test_serif_rail.py
 M tests/test_serif_subject.py
 M tests/test_source_text_occupancy.py
 M tests/test_spatiotemporal_candidates.py
 M tests/test_speech_anchored_timing.py
 M tests/test_stacked_condensed.py
 M tests/test_style_profiles.py
 M tests/test_style_resolution.py
 D tests/test_style_v1.py
 D tests/test_style_v2.py
 D tests/test_style_v3.py
 M tests/test_subject_palette.py
 M tests/test_subtitle_modes.py
 M tests/test_template_registry.py
 M tests/test_transcript_normalizer.py
 M tests/test_typography.py
 M tests/test_typography_architecture.py
 M tests/test_vision.py
 M tests/test_visual_classification_evaluation.py
 M tests/test_visual_genre.py
 M tests/test_visual_style_plan.py
 M tests/test_web_server.py
 M tests/test_word_reveal_timing.py
 M web/app.js
 M web/index.html
 M web/server.py
?? benchmarks/competitor/
?? benchmarks/datasets/
?? benchmarks/evaluations/
?? benchmarks/generated/
?? benchmarks/manifests/
?? docs/ARCHITECTURE.md
?? docs/BENCHMARKING.md
?? docs/PLACEMENT.md
?? docs/REPOSITORY_CLEANUP_AUDIT.md
?? docs/REPOSITORY_CLEANUP_RESULTS.md
?? docs/TEMPLATES.md
?? scripts/benchmark/
?? scripts/diagnostics/
?? scripts/maintenance/
?? scripts/showcase/
?? tests/test_caption_treatment_director.py
?? tests/test_creative_plan_audit.py
?? tests/test_creative_semantics.py
?? tests/test_dynamic_renderer.py
?? tests/test_editorial_renderer.py
?? tests/test_manual_design_margins.py
?? tests/test_motion_intelligence.py
?? tests/test_occlusion.py
?? tests/test_package_imports.py
?? tests/test_phrase_chunking.py
?? tests/test_pipeline_plan_authority.py
?? tests/test_placement.py
?? tests/test_podcast_placement_stability.py
?? tests/test_polished_renderer.py
?? tests/test_speaker_relative_placement.py
```

## Placement comparison evidence

| Clip | Status | Legacy forbidden collisions | Greedy | Temporal |
|---|---|---:|---:|---:|
| asus_product_tech | complete | 0 | 1 | 1 |
| tom_holland_social_anxiety_01 | complete | 0 | 0 | 0 |

Comparison shares acquired evidence, checks deterministic repeat placement and validates rendered exports/audio. ASUS has one forbidden collision for each spatiotemporal selector versus zero for legacy, so the measured sample already blocks removal of the default. Tom Holland has zero for all three. See local `benchmarks/generated/placement-cleanup/report.json` for full safety, timing, proximity and cut metrics. All-eight comparative acceptance is also unverified; consolidation remains DEFERRED.
