# Repository cleanup audit

Audit captured before cleanup on 2026-10-05. Initial working tree was clean. This is a structural cleanup; template designs, replay schemas, fonts, occupancy, containment and renderer behavior are protected.

## Current tree and statistics

```json
{
  "tracked_files": 754,
  "python_files": 296,
  "test_files": 109,
  "scripts": 49,
  "docs": 25,
  "tracked_binary_bytes": 129363942
}
```

Canonical source already lives in numbered layers plus core. Root src contains import aliases; scripts are flat; benchmarks mix input manifests and generated reports; docs mix current contracts with development notes. web is a small Python server and static client. assets includes bundled fonts and the required face detector.

## Findings and ownership

- Root alias injection eagerly imports many modules and suppresses failures. Tests, scripts and mock targets still use aliases. Migrate imports and patch strings together.
- StyleVersion, boolean flags, renderer branches and old preset IDs remain active in tests and production category styling. Naming cleanup must preserve branch selection and persisted snapshots; renderer consolidation requires independent acceptance.
- The six current manual templates use adaptation, CreativePlan compilation, layout approval and sealed replay. Normal shares the underlying layout/render infrastructure. Contextual AI planning is an existing optional route; Auto Designer is not implemented.
- Design-system evaluation has its own policy, geometry and execution modules and conditional pipeline replacement. No current template imports its primitives. Remove its shell and callers after baseline checks.
- Podcast short-form styling is referenced by historical scripts and tests, not pipeline. Podcast placement and format policies ARE active and must remain.
- style_selector is a one-method bridge to resolve_style_profile. Replace callers and preserve assertions.
- Both chunkers and both placement engines have active callers. No deletion before dedicated benchmark acceptance.
- Generated output reports and font previews are tracked. Archive outside the repository before removing from source control.

## Source compatibility map

| Removed path | Canonical owner | Referencing files (text search) |
|---|---|---|
| `src.models` | `src.core.models` |  |
| `src.pipeline_support` | `src.core.pipeline_support` |  |
| `src.layout` | `src._4_layout.layout` |  |
| `src.caption_composition` | `src._4_layout.caption_composition` |  |
| `src.renderer` | `src._5_render.renderer` | `tests/test_creative_planning.py` |
| `src.caption_style_presets` | `src._3_creative.style.caption_style_presets` |  |
| `src.presets` | `src._3_creative.style.presets` |  |
| `src.styles` | `src._3_creative.style.styles` |  |
| `src.style_library` | `src._3_creative.style.style_library` |  |
| `src.style_profiles` | `src._3_creative.style.style_profiles` |  |
| `src.style_resolver` | `src._3_creative.style.style_resolver` |  |
| `src.style_selector` | `src._3_creative.style.style_selector` |  |
| `src.template_registry` | `src._3_creative.style.template_registry` |  |
| `src.podcast_short_form` | `src._3_creative.style.podcast_short_form` | `scripts/podcast_short_form/review.py`, `scripts/podcast_short_form/showcase.py`, `tests/test_podcast_short_form.py` |
| `src.display_text` | `src._3_creative.typography.display_text` |  |
| `src.font_profiles` | `src._3_creative.typography.font_profiles` |  |
| `src.typography` | `src._3_creative.typography.typography` |  |
| `src.creative_profile` | `src._3_creative.semantics.creative_profile` |  |
| `src.semantic_rules` | `src._3_creative.semantics.semantic_rules` |  |
| `src.caption_analysis` | `src._3_creative.planning.caption_analysis` |  |
| `src.creative_director` | `src._3_creative.planning.caption_treatment_director` |  |
| `src.caption_treatment_director` | `src._3_creative.planning.caption_treatment_director` |  |
| `src.creative_planning` | `src._3_creative.planning.creative_planning` | `tests/test_creative_planning.py`, `tests/test_production_configuration.py` |
| `src.palette_registry` | `src._3_creative.palette.palette_registry` |  |
| `src.placement` | `src._3_creative.placement.placement` |  |
| `src.placement_policy` | `src._3_creative.placement.placement_policy` |  |
| `src.podcast_placement` | `src._3_creative.placement.podcast_placement` |  |
| `src.occlusion` | `src._3_creative.placement.occlusion_policy` |  |
| `src.ffmpeg` | `src._0_media.ffmpeg` | `scripts/benchmark_asr_ark.py`, `scripts/check_benchmark_environment.py`, `scripts/creative_planning/replay_demo.py`, `scripts/evaluate_benchmarks.py`, `scripts/evaluate_caption_compositions.py`, `scripts/evaluate_caption_style_presets.py`, `scripts/evaluate_creative_planning_v2.py`, `scripts/evaluate_mvp_candidates.py`, `scripts/evaluate_podcast_placement.py`, `scripts/evaluate_production_profiles.py`, `scripts/evaluate_visual_classification.py`, `scripts/generate_baselines.py`, `scripts/podcast_short_form/review.py`, `scripts/podcast_short_form/showcase.py`, `scripts/podcast_stability_evaluation.py`, `scripts/render_creative_comparison.py`, `scripts/run_canonical_production_benchmark.py`, `tests/test_acoustic_timing.py`, `tests/test_adaptive_placement.py`, `tests/test_audit_fixes.py`, `tests/test_caption_style_presets.py`, `tests/test_content_classification.py`, `tests/test_production_configuration.py`, `tests/test_regressions.py`, `tests/test_style_profiles.py`, `tests/test_visual_genre.py` |
| `src.compositor` | `src._5_render.compositor` | `scripts/creative_planning/replay_demo.py`, `scripts/evaluate_caption_style_presets.py`, `scripts/evaluate_mvp_candidates.py`, `scripts/evaluate_podcast_placement.py`, `scripts/evaluate_podcast_speech.py`, `scripts/podcast_short_form/review.py`, `scripts/podcast_short_form/showcase.py`, `scripts/podcast_stability_evaluation.py`, `tests/test_acoustic_timing.py`, `tests/test_audit_fixes.py`, `tests/test_caption_intelligence.py`, `tests/test_layer5_render.py`, `tests/test_phase4_occlusion.py`, `tests/test_regressions.py`, `tests/test_style_v2.py`, `tests/test_style_v3.py` |
| `src.vision` | `src._1_understanding.vision` | `scripts/evaluate_podcast_placement.py`, `scripts/evaluate_podcast_speech.py`, `scripts/podcast_stability_evaluation.py`, `tests/test_adaptive_placement.py`, `tests/test_audit_fixes.py`, `tests/test_vision.py` |
| `src.classification_evaluation` | `src._1_understanding.classification_evaluation` | `scripts/evaluate_content_classification.py`, `tests/test_classification_evaluation.py`, `tests/test_content_format_routing.py` |
| `src.acronyms` | `src._2_speech.acronyms` |  |
| `src.chunking_rules` | `src._2_speech.chunking_rules` | `scripts/benchmark_utils.py` |
| `src.caption_chunker` | `src._2_speech.caption_chunker` | `scripts/benchmark_asr_ark.py`, `scripts/benchmark_utils.py`, `scripts/compare_chunkers.py`, `scripts/diagnose_timing.py`, `scripts/evaluate_production_profiles.py`, `scripts/evaluate_production_speech_baseline.py`, `tests/test_audit_fixes.py`, `tests/test_caption_intelligence.py`, `tests/test_phrase_chunker_v2.py`, `tests/test_style_v2.py`, `tests/test_transcript_normalizer.py` |
| `src.caption_chunker_v2` | `src._2_speech.caption_chunker_v2` | `scripts/benchmark_asr_ark.py`, `scripts/compare_chunkers.py`, `tests/test_phrase_chunker_v2.py` |
| `src.transcript_normalizer` | `src._2_speech.transcript_normalizer` | `scripts/benchmark_asr_ark.py`, `scripts/evaluate_production_profiles.py`, `scripts/evaluate_production_speech_baseline.py`, `scripts/evaluate_visual_classification.py`, `tests/test_transcript_normalizer.py` |
| `src.pause_analyzer` | `src._2_speech.pause_analyzer` |  |
| `src.understanding` | `src._1_understanding` | `scripts/evaluate_content_classification.py`, `scripts/evaluate_production_profiles.py`, `scripts/evaluate_visual_classification.py`, `tests/test_classification_evaluation.py`, `tests/test_content_classification.py`, `tests/test_content_format_routing.py`, `tests/test_content_profile.py`, `tests/test_creative_production.py`, `tests/test_palette_registry.py`, `tests/test_semantic_genre.py`, `tests/test_template_registry.py`, `tests/test_visual_classification_evaluation.py`, `tests/test_visual_genre.py` |
| `src.understanding.content_classification` | `src._1_understanding.content_classification` | `scripts/evaluate_content_classification.py`, `scripts/evaluate_production_profiles.py`, `scripts/evaluate_visual_classification.py`, `tests/test_classification_evaluation.py`, `tests/test_content_classification.py`, `tests/test_content_format_routing.py`, `tests/test_content_profile.py`, `tests/test_creative_production.py`, `tests/test_semantic_genre.py`, `tests/test_visual_classification_evaluation.py`, `tests/test_visual_genre.py` |
| `src.understanding.content_profile` | `src._1_understanding.content_profile` | `scripts/evaluate_production_profiles.py`, `tests/test_content_format_routing.py`, `tests/test_content_profile.py`, `tests/test_palette_registry.py`, `tests/test_template_registry.py` |
| `src.understanding.semantic_genre` | `src._1_understanding.semantic_genre` | `scripts/evaluate_content_classification.py`, `scripts/evaluate_production_profiles.py`, `scripts/evaluate_visual_classification.py`, `tests/test_semantic_genre.py` |
| `src.understanding.visual_genre` | `src._1_understanding.visual_genre` | `scripts/evaluate_production_profiles.py`, `scripts/evaluate_visual_classification.py`, `tests/test_visual_genre.py` |
| `src.understanding.vision` | `src._1_understanding.vision` |  |
| `src.speech` | `src._2_speech` | `scripts/evaluate_production_profiles.py`, `src/_3_creative/planning/caption_treatment_director.py`, `tests/speech/test_prominence.py`, `tests/test_acoustic_timing.py`, `tests/test_audit_fixes.py`, `tests/test_content_format_routing.py`, `tests/test_creative_director_v2.py`, `tests/test_creative_v11.py`, `tests/test_pipeline_integration.py`, `tests/test_regressions.py`, `tests/test_transcript_normalizer.py` |
| `src.speech.alignment` | `src._2_speech.alignment` | `tests/test_acoustic_timing.py`, `tests/test_audit_fixes.py`, `tests/test_regressions.py`, `tests/test_transcript_normalizer.py` |
| `src.speech.transcription` | `src._2_speech.transcription` | `scripts/evaluate_production_profiles.py`, `tests/test_acoustic_timing.py`, `tests/test_regressions.py` |
| `src.speech.prosody` | `src._2_speech.prosody` | `src/_3_creative/planning/caption_treatment_director.py`, `tests/test_creative_director_v2.py`, `tests/test_pipeline_integration.py` |
| `src.speech.prominence` | `src._2_speech.prominence` | `scripts/evaluate_production_profiles.py`, `tests/speech/test_prominence.py`, `tests/test_content_format_routing.py`, `tests/test_creative_director_v2.py` |
| `src.speech.acronyms` | `src._2_speech.acronyms` |  |
| `src.speech.chunking_rules` | `src._2_speech.chunking_rules` |  |
| `src.speech.caption_chunker` | `src._2_speech.caption_chunker` |  |
| `src.speech.caption_chunker_v2` | `src._2_speech.caption_chunker_v2` |  |
| `src.speech.transcript_normalizer` | `src._2_speech.transcript_normalizer` |  |
| `src.speech.pause_analyzer` | `src._2_speech.pause_analyzer` |  |
| `src.creative_planning.context` | `src._3_creative.planning.creative_planning.context` |  |
| `src.creative_planning.contracts` | `src._3_creative.planning.creative_planning.contracts` |  |
| `src.creative_planning.planner` | `src._3_creative.planning.creative_planning.planner` |  |
| `src.creative_planning.provider` | `src._3_creative.planning.creative_planning.provider` |  |
| `src.creative_planning.rendering` | `src._3_creative.planning.creative_planning.rendering` |  |
| `src.creative_planning.runtime` | `src._3_creative.planning.creative_planning.runtime` | `tests/test_creative_planning.py`, `tests/test_production_configuration.py` |

## File-by-file disposition

KEEP means current source/coverage/data or retained pending deeper semantic inspection. DEFER items must not be deleted speculatively. Dispositions are proposed, not proof of deletion.

| Path | Decision | Reason |
|---|---|---|
| `.gitignore` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `AGENTS.md` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `CODEBASE_AUDIT.md` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `LICENSE` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `README.md` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Abril_Fatface/AbrilFatface-Regular.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Abril_Fatface/OFL.txt` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Alex_Brush/AlexBrush-Regular.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Alex_Brush/OFL.txt` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Allura/Allura-Regular.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Allura/OFL.txt` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Anton/Anton-Regular.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Anton/OFL.txt` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Audiowide/Audiowide-Regular.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Audiowide/OFL.txt` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Bangers/Bangers-Regular.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Bangers/OFL.txt` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Black_Ops_One/BlackOpsOne-Regular.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Black_Ops_One/OFL.txt` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Bungee/Bungee-Regular.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Bungee/OFL.txt` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Bungee_Inline/BungeeInline-Regular.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Bungee_Inline/OFL.txt` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Chewy/Chewy-Regular.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Chewy/LICENSE.txt` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Cinzel/Cinzel-VariableFont_wght.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Cinzel/OFL.txt` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Cinzel/README.txt` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Cinzel/static/Cinzel-Black.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Cinzel/static/Cinzel-Bold.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Cinzel/static/Cinzel-ExtraBold.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Cinzel/static/Cinzel-Medium.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Cinzel/static/Cinzel-Regular.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Cinzel/static/Cinzel-SemiBold.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Cormorant_Garamond/CormorantGaramond-Italic-VariableFont_wght.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Cormorant_Garamond/CormorantGaramond-VariableFont_wght.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Cormorant_Garamond/OFL.txt` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Cormorant_Garamond/README.txt` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Cormorant_Garamond/static/CormorantGaramond-Bold.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Cormorant_Garamond/static/CormorantGaramond-BoldItalic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Cormorant_Garamond/static/CormorantGaramond-Italic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Cormorant_Garamond/static/CormorantGaramond-Light.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Cormorant_Garamond/static/CormorantGaramond-LightItalic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Cormorant_Garamond/static/CormorantGaramond-Medium.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Cormorant_Garamond/static/CormorantGaramond-MediumItalic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Cormorant_Garamond/static/CormorantGaramond-Regular.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Cormorant_Garamond/static/CormorantGaramond-SemiBold.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Cormorant_Garamond/static/CormorantGaramond-SemiBoldItalic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/DM_Serif_Display/DMSerifDisplay-Italic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/DM_Serif_Display/DMSerifDisplay-Regular.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/DM_Serif_Display/OFL.txt` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Dancing_Script/DancingScript-VariableFont_wght.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Dancing_Script/OFL.txt` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Dancing_Script/README.txt` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Dancing_Script/static/DancingScript-Bold.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Dancing_Script/static/DancingScript-Medium.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Dancing_Script/static/DancingScript-Regular.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Dancing_Script/static/DancingScript-SemiBold.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Exo_2/Exo2-Italic-VariableFont_wght.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Exo_2/Exo2-VariableFont_wght.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Exo_2/OFL.txt` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Exo_2/README.txt` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Exo_2/static/Exo2-Black.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Exo_2/static/Exo2-BlackItalic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Exo_2/static/Exo2-Bold.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Exo_2/static/Exo2-BoldItalic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Exo_2/static/Exo2-ExtraBold.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Exo_2/static/Exo2-ExtraBoldItalic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Exo_2/static/Exo2-ExtraLight.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Exo_2/static/Exo2-ExtraLightItalic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Exo_2/static/Exo2-Italic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Exo_2/static/Exo2-Light.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Exo_2/static/Exo2-LightItalic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Exo_2/static/Exo2-Medium.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Exo_2/static/Exo2-MediumItalic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Exo_2/static/Exo2-Regular.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Exo_2/static/Exo2-SemiBold.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Exo_2/static/Exo2-SemiBoldItalic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Exo_2/static/Exo2-Thin.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Exo_2/static/Exo2-ThinItalic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fraunces/Fraunces-Italic-VariableFont_SOFT,WONK,opsz,wght.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fraunces/Fraunces-VariableFont_SOFT,WONK,opsz,wght.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fraunces/OFL.txt` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fraunces/README.txt` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fraunces/static/Fraunces_72pt-Black.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fraunces/static/Fraunces_72pt-BlackItalic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fraunces/static/Fraunces_72pt-Bold.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fraunces/static/Fraunces_72pt-BoldItalic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fraunces/static/Fraunces_72pt-Italic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fraunces/static/Fraunces_72pt-Light.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fraunces/static/Fraunces_72pt-LightItalic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fraunces/static/Fraunces_72pt-Regular.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fraunces/static/Fraunces_72pt-SemiBold.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fraunces/static/Fraunces_72pt-SemiBoldItalic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fraunces/static/Fraunces_72pt-Thin.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fraunces/static/Fraunces_72pt-ThinItalic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fraunces/static/Fraunces_72pt_Soft-Black.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fraunces/static/Fraunces_72pt_Soft-BlackItalic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fraunces/static/Fraunces_72pt_Soft-Bold.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fraunces/static/Fraunces_72pt_Soft-BoldItalic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fraunces/static/Fraunces_72pt_Soft-Italic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fraunces/static/Fraunces_72pt_Soft-Light.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fraunces/static/Fraunces_72pt_Soft-LightItalic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fraunces/static/Fraunces_72pt_Soft-Regular.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fraunces/static/Fraunces_72pt_Soft-SemiBold.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fraunces/static/Fraunces_72pt_Soft-SemiBoldItalic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fraunces/static/Fraunces_72pt_Soft-Thin.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fraunces/static/Fraunces_72pt_Soft-ThinItalic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fraunces/static/Fraunces_72pt_SuperSoft-Black.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fraunces/static/Fraunces_72pt_SuperSoft-BlackItalic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fraunces/static/Fraunces_72pt_SuperSoft-Bold.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fraunces/static/Fraunces_72pt_SuperSoft-BoldItalic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fraunces/static/Fraunces_72pt_SuperSoft-Italic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fraunces/static/Fraunces_72pt_SuperSoft-Light.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fraunces/static/Fraunces_72pt_SuperSoft-LightItalic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fraunces/static/Fraunces_72pt_SuperSoft-Regular.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fraunces/static/Fraunces_72pt_SuperSoft-SemiBold.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fraunces/static/Fraunces_72pt_SuperSoft-SemiBoldItalic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fraunces/static/Fraunces_72pt_SuperSoft-Thin.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fraunces/static/Fraunces_72pt_SuperSoft-ThinItalic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fredoka/Fredoka-VariableFont_wdth,wght.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fredoka/OFL.txt` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fredoka/README.txt` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fredoka/static/Fredoka-Bold.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fredoka/static/Fredoka-Light.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fredoka/static/Fredoka-Medium.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fredoka/static/Fredoka-Regular.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fredoka/static/Fredoka-SemiBold.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fredoka/static/Fredoka_Condensed-Bold.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fredoka/static/Fredoka_Condensed-Light.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fredoka/static/Fredoka_Condensed-Medium.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fredoka/static/Fredoka_Condensed-Regular.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fredoka/static/Fredoka_Condensed-SemiBold.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fredoka/static/Fredoka_Expanded-Bold.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fredoka/static/Fredoka_Expanded-Light.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fredoka/static/Fredoka_Expanded-Medium.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fredoka/static/Fredoka_Expanded-Regular.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fredoka/static/Fredoka_Expanded-SemiBold.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fredoka/static/Fredoka_SemiCondensed-Bold.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fredoka/static/Fredoka_SemiCondensed-Light.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fredoka/static/Fredoka_SemiCondensed-Medium.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fredoka/static/Fredoka_SemiCondensed-Regular.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fredoka/static/Fredoka_SemiCondensed-SemiBold.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fredoka/static/Fredoka_SemiExpanded-Bold.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fredoka/static/Fredoka_SemiExpanded-Light.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fredoka/static/Fredoka_SemiExpanded-Medium.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fredoka/static/Fredoka_SemiExpanded-Regular.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Fredoka/static/Fredoka_SemiExpanded-SemiBold.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Great_Vibes/GreatVibes-Regular.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Great_Vibes/OFL.txt` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Hachi_Maru_Pop/HachiMaruPop-Regular.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Hachi_Maru_Pop/OFL.txt` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Inter/Inter-Italic-VariableFont_opsz,wght.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Inter/Inter-VariableFont_opsz,wght.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Inter/OFL.txt` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Inter/README.txt` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Inter/static/Inter_18pt-Black.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Inter/static/Inter_18pt-BlackItalic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Inter/static/Inter_18pt-Bold.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Inter/static/Inter_18pt-BoldItalic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Inter/static/Inter_18pt-ExtraBold.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Inter/static/Inter_18pt-ExtraBoldItalic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Inter/static/Inter_18pt-ExtraLight.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Inter/static/Inter_18pt-ExtraLightItalic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Inter/static/Inter_18pt-Italic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Inter/static/Inter_18pt-Light.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Inter/static/Inter_18pt-LightItalic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Inter/static/Inter_18pt-Medium.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Inter/static/Inter_18pt-MediumItalic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Inter/static/Inter_18pt-Regular.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Inter/static/Inter_18pt-SemiBold.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Inter/static/Inter_18pt-SemiBoldItalic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Inter/static/Inter_18pt-Thin.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Inter/static/Inter_18pt-ThinItalic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Inter/static/Inter_24pt-Black.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Inter/static/Inter_24pt-BlackItalic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Inter/static/Inter_24pt-Bold.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Inter/static/Inter_24pt-BoldItalic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Inter/static/Inter_24pt-ExtraBold.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Inter/static/Inter_24pt-ExtraBoldItalic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Inter/static/Inter_24pt-ExtraLight.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Inter/static/Inter_24pt-ExtraLightItalic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Inter/static/Inter_24pt-Italic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Inter/static/Inter_24pt-Light.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Inter/static/Inter_24pt-LightItalic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Inter/static/Inter_24pt-Medium.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Inter/static/Inter_24pt-MediumItalic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Inter/static/Inter_24pt-Regular.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Inter/static/Inter_24pt-SemiBold.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Inter/static/Inter_24pt-SemiBoldItalic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Inter/static/Inter_24pt-Thin.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Inter/static/Inter_24pt-ThinItalic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Inter/static/Inter_28pt-Black.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Inter/static/Inter_28pt-BlackItalic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Inter/static/Inter_28pt-Bold.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Inter/static/Inter_28pt-BoldItalic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Inter/static/Inter_28pt-ExtraBold.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Inter/static/Inter_28pt-ExtraBoldItalic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Inter/static/Inter_28pt-ExtraLight.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Inter/static/Inter_28pt-ExtraLightItalic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Inter/static/Inter_28pt-Italic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Inter/static/Inter_28pt-Light.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Inter/static/Inter_28pt-LightItalic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Inter/static/Inter_28pt-Medium.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Inter/static/Inter_28pt-MediumItalic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Inter/static/Inter_28pt-Regular.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Inter/static/Inter_28pt-SemiBold.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Inter/static/Inter_28pt-SemiBoldItalic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Inter/static/Inter_28pt-Thin.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Inter/static/Inter_28pt-ThinItalic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Italianno/Italianno-Regular.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Italianno/OFL.txt` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Kalam/Kalam-Bold.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Kalam/Kalam-Light.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Kalam/Kalam-Regular.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Kalam/OFL.txt` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/League_Spartan/LeagueSpartan-VariableFont_wght.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/League_Spartan/OFL.txt` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/League_Spartan/README.txt` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/League_Spartan/static/LeagueSpartan-Black.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/League_Spartan/static/LeagueSpartan-Bold.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/League_Spartan/static/LeagueSpartan-ExtraBold.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/League_Spartan/static/LeagueSpartan-ExtraLight.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/League_Spartan/static/LeagueSpartan-Light.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/League_Spartan/static/LeagueSpartan-Medium.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/League_Spartan/static/LeagueSpartan-Regular.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/League_Spartan/static/LeagueSpartan-SemiBold.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/League_Spartan/static/LeagueSpartan-Thin.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Lilita_One/LilitaOne-Regular.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Lilita_One/OFL.txt` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Mochiy_Pop_One/MochiyPopOne-Regular.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Mochiy_Pop_One/OFL.txt` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Montserrat/Montserrat-Italic-VariableFont_wght.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Montserrat/Montserrat-VariableFont_wght.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Montserrat/OFL.txt` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Montserrat/README.txt` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Montserrat/static/Montserrat-Black.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Montserrat/static/Montserrat-BlackItalic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Montserrat/static/Montserrat-Bold.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Montserrat/static/Montserrat-BoldItalic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Montserrat/static/Montserrat-ExtraBold.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Montserrat/static/Montserrat-ExtraBoldItalic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Montserrat/static/Montserrat-ExtraLight.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Montserrat/static/Montserrat-ExtraLightItalic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Montserrat/static/Montserrat-Italic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Montserrat/static/Montserrat-Light.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Montserrat/static/Montserrat-LightItalic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Montserrat/static/Montserrat-Medium.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Montserrat/static/Montserrat-MediumItalic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Montserrat/static/Montserrat-Regular.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Montserrat/static/Montserrat-SemiBold.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Montserrat/static/Montserrat-SemiBoldItalic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Montserrat/static/Montserrat-Thin.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Montserrat/static/Montserrat-ThinItalic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Orbitron/OFL.txt` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Orbitron/Orbitron-VariableFont_wght.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Orbitron/README.txt` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Orbitron/static/Orbitron-Black.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Orbitron/static/Orbitron-Bold.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Orbitron/static/Orbitron-ExtraBold.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Orbitron/static/Orbitron-Medium.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Orbitron/static/Orbitron-Regular.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Orbitron/static/Orbitron-SemiBold.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Outfit/OFL.txt` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Outfit/Outfit-VariableFont_wght.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Outfit/README.txt` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Outfit/static/Outfit-Black.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Outfit/static/Outfit-Bold.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Outfit/static/Outfit-ExtraBold.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Outfit/static/Outfit-ExtraLight.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Outfit/static/Outfit-Light.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Outfit/static/Outfit-Medium.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Outfit/static/Outfit-Regular.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Outfit/static/Outfit-SemiBold.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Outfit/static/Outfit-Thin.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Permanent_Marker/LICENSE.txt` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Permanent_Marker/PermanentMarker-Regular.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Pinyon_Script/OFL.txt` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Pinyon_Script/PinyonScript-Regular.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Playfair_Display/OFL.txt` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Playfair_Display/PlayfairDisplay-Italic-VariableFont_wght.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Playfair_Display/PlayfairDisplay-VariableFont_wght.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Playfair_Display/README.txt` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Playfair_Display/static/PlayfairDisplay-Black.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Playfair_Display/static/PlayfairDisplay-BlackItalic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Playfair_Display/static/PlayfairDisplay-Bold.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Playfair_Display/static/PlayfairDisplay-BoldItalic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Playfair_Display/static/PlayfairDisplay-ExtraBold.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Playfair_Display/static/PlayfairDisplay-ExtraBoldItalic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Playfair_Display/static/PlayfairDisplay-Italic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Playfair_Display/static/PlayfairDisplay-Medium.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Playfair_Display/static/PlayfairDisplay-MediumItalic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Playfair_Display/static/PlayfairDisplay-Regular.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Playfair_Display/static/PlayfairDisplay-SemiBold.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Playfair_Display/static/PlayfairDisplay-SemiBoldItalic.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Rampart_One/OFL.txt` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Rampart_One/RampartOne-Regular.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Rubik_Mono_One/OFL.txt` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Rubik_Mono_One/RubikMonoOne-Regular.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Russo_One/OFL.txt` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Russo_One/RussoOne-Regular.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/SOURCES.md` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Space_Grotesk/OFL.txt` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Space_Grotesk/README.txt` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Space_Grotesk/SpaceGrotesk-VariableFont_wght.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Space_Grotesk/static/SpaceGrotesk-Bold.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Space_Grotesk/static/SpaceGrotesk-Light.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Space_Grotesk/static/SpaceGrotesk-Medium.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Space_Grotesk/static/SpaceGrotesk-Regular.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Space_Grotesk/static/SpaceGrotesk-SemiBold.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Unbounded/OFL.txt` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Unbounded/README.txt` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Unbounded/Unbounded-VariableFont_wght.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Unbounded/static/Unbounded-Black.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Unbounded/static/Unbounded-Bold.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Unbounded/static/Unbounded-ExtraBold.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Unbounded/static/Unbounded-ExtraLight.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Unbounded/static/Unbounded-Light.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Unbounded/static/Unbounded-Medium.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Unbounded/static/Unbounded-Regular.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Unbounded/static/Unbounded-SemiBold.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Yusei_Magic/OFL.txt` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/Yusei_Magic/YuseiMagic-Regular.ttf` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/__init__.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/catalog.json` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/fonts/semantic_metadata.json` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/inputs/.gitkeep` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `assets/models/face_detection_yunet_2023mar.onnx` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `benchmarks/BENCHMARK_EXPANSION_PLAN.md` | MIGRATE | Purpose-based dataset/manifest/evaluation organization |
| `benchmarks/README.md` | MIGRATE | Purpose-based dataset/manifest/evaluation organization |
| `benchmarks/STYLE_V2_REVIEW.md` | DELETE | Historical review/experiment; verify remaining consumers |
| `benchmarks/STYLE_V3_REVIEW.md` | DELETE | Historical review/experiment; verify remaining consumers |
| `benchmarks/STYLE_V3_ROBOTO_REVIEW.md` | DELETE | Historical review/experiment; verify remaining consumers |
| `benchmarks/baseline_outputs/.gitkeep` | MIGRATE | Purpose-based dataset/manifest/evaluation organization |
| `benchmarks/benchmark_manifest.json` | MIGRATE | Purpose-based dataset/manifest/evaluation organization |
| `benchmarks/competitor_caption_benchmark/ARCHITECTURE_NOTES.md` | MIGRATE | Purpose-based dataset/manifest/evaluation organization |
| `benchmarks/competitor_caption_benchmark/README.md` | MIGRATE | Purpose-based dataset/manifest/evaluation organization |
| `benchmarks/competitor_caption_benchmark/comparisons/.gitkeep` | MIGRATE | Purpose-based dataset/manifest/evaluation organization |
| `benchmarks/competitor_caption_benchmark/manifest.json` | MIGRATE | Purpose-based dataset/manifest/evaluation organization |
| `benchmarks/competitor_caption_benchmark/reports/.gitkeep` | MIGRATE | Purpose-based dataset/manifest/evaluation organization |
| `benchmarks/competitor_caption_benchmark/review_template.json` | MIGRATE | Purpose-based dataset/manifest/evaluation organization |
| `benchmarks/competitor_outputs/.gitkeep` | MIGRATE | Purpose-based dataset/manifest/evaluation organization |
| `benchmarks/content_classification_manifest.json` | MIGRATE | Purpose-based dataset/manifest/evaluation organization |
| `benchmarks/day8_bucket_transcript.txt` | DELETE | Historical review/experiment; verify remaining consumers |
| `benchmarks/day8_mvp_manifest.json` | DELETE | Historical review/experiment; verify remaining consumers |
| `benchmarks/inputs/.gitkeep` | MIGRATE | Purpose-based dataset/manifest/evaluation organization |
| `benchmarks/inputs/genre_expansion/SOURCES.md` | MIGRATE | Purpose-based dataset/manifest/evaluation organization |
| `benchmarks/metadata/.gitkeep` | MIGRATE | Purpose-based dataset/manifest/evaluation organization |
| `benchmarks/production_profiles/development_manifest.json` | MIGRATE | Purpose-based dataset/manifest/evaluation organization |
| `benchmarks/reference_designs/cinematic_kinetic_editorial/README.md` | DELETE | Evaluation-only alternative execution path; remove callers first |
| `benchmarks/reference_designs/cinematic_kinetic_editorial/f1_reference_annotation.json` | DELETE | Evaluation-only alternative execution path; remove callers first |
| `benchmarks/reference_designs/cinematic_kinetic_editorial/resolved_policy.json` | DELETE | Evaluation-only alternative execution path; remove callers first |
| `benchmarks/reports/.gitkeep` | MIGRATE | Purpose-based dataset/manifest/evaluation organization |
| `benchmarks/reports/asr_benchmark_data/asr_benchmark_results.json` | ARCHIVE-OUTSIDE-REPO | Generated evaluation output; preserve external copy |
| `benchmarks/reports/asr_benchmark_data/production_speech_baseline_evaluation.json` | ARCHIVE-OUTSIDE-REPO | Generated evaluation output; preserve external copy |
| `benchmarks/reports/layer3_placement_data/debug_visualizations/asus_product_tech_cap_0_bottom-center-safe.jpg` | ARCHIVE-OUTSIDE-REPO | Generated evaluation output; preserve external copy |
| `benchmarks/reports/layer3_placement_data/debug_visualizations/asus_product_tech_cap_13_bottom-center-safe.jpg` | ARCHIVE-OUTSIDE-REPO | Generated evaluation output; preserve external copy |
| `benchmarks/reports/layer3_placement_data/debug_visualizations/podcast_interview_01_cap_0_bottom-center-safe.jpg` | ARCHIVE-OUTSIDE-REPO | Generated evaluation output; preserve external copy |
| `benchmarks/reports/layer3_placement_data/debug_visualizations/podcast_interview_01_cap_0_lower-right.jpg` | ARCHIVE-OUTSIDE-REPO | Generated evaluation output; preserve external copy |
| `benchmarks/reports/layer3_placement_data/debug_visualizations/podcast_interview_01_cap_15_bottom-center-safe.jpg` | ARCHIVE-OUTSIDE-REPO | Generated evaluation output; preserve external copy |
| `benchmarks/reports/layer3_placement_data/debug_visualizations/podcast_interview_01_cap_15_lower-left.jpg` | ARCHIVE-OUTSIDE-REPO | Generated evaluation output; preserve external copy |
| `benchmarks/reports/layer3_placement_data/debug_visualizations/tom_holland_social_anxiety_01_cap_0_bottom-center-safe.jpg` | ARCHIVE-OUTSIDE-REPO | Generated evaluation output; preserve external copy |
| `benchmarks/reports/layer3_placement_data/debug_visualizations/tom_holland_social_anxiety_01_cap_12_bottom-center-safe.jpg` | ARCHIVE-OUTSIDE-REPO | Generated evaluation output; preserve external copy |
| `benchmarks/reports/layer3_placement_data/editorial_compositing/asus_product_cutout.png` | ARCHIVE-OUTSIDE-REPO | Generated evaluation output; preserve external copy |
| `benchmarks/reports/layer3_placement_data/editorial_compositing/asus_product_mask.png` | ARCHIVE-OUTSIDE-REPO | Generated evaluation output; preserve external copy |
| `benchmarks/reports/layer3_placement_data/editorial_compositing/asus_product_outline.jpg` | ARCHIVE-OUTSIDE-REPO | Generated evaluation output; preserve external copy |
| `benchmarks/reports/layer3_placement_data/editorial_compositing/asus_product_text_behind.jpg` | ARCHIVE-OUTSIDE-REPO | Generated evaluation output; preserve external copy |
| `benchmarks/reports/layer3_placement_data/editorial_compositing/smriti_mandhana_cutout.png` | ARCHIVE-OUTSIDE-REPO | Generated evaluation output; preserve external copy |
| `benchmarks/reports/layer3_placement_data/editorial_compositing/smriti_mandhana_mask.png` | ARCHIVE-OUTSIDE-REPO | Generated evaluation output; preserve external copy |
| `benchmarks/reports/layer3_placement_data/editorial_compositing/smriti_mandhana_outline.jpg` | ARCHIVE-OUTSIDE-REPO | Generated evaluation output; preserve external copy |
| `benchmarks/reports/layer3_placement_data/editorial_compositing/smriti_mandhana_text_behind.jpg` | ARCHIVE-OUTSIDE-REPO | Generated evaluation output; preserve external copy |
| `benchmarks/reports/layer3_placement_data/editorial_compositing/tom_holland_cutout.png` | ARCHIVE-OUTSIDE-REPO | Generated evaluation output; preserve external copy |
| `benchmarks/reports/layer3_placement_data/editorial_compositing/tom_holland_mask.png` | ARCHIVE-OUTSIDE-REPO | Generated evaluation output; preserve external copy |
| `benchmarks/reports/layer3_placement_data/editorial_compositing/tom_holland_outline.jpg` | ARCHIVE-OUTSIDE-REPO | Generated evaluation output; preserve external copy |
| `benchmarks/reports/layer3_placement_data/editorial_compositing/tom_holland_text_behind.jpg` | ARCHIVE-OUTSIDE-REPO | Generated evaluation output; preserve external copy |
| `benchmarks/reports/layer3_placement_data/layer1_and_layer3_comprehensive_evaluation.json` | ARCHIVE-OUTSIDE-REPO | Generated evaluation output; preserve external copy |
| `benchmarks/reports/layer3_placement_data/layer3_placement_evaluation.json` | ARCHIVE-OUTSIDE-REPO | Generated evaluation output; preserve external copy |
| `benchmarks/reports/media/.gitkeep` | MIGRATE | Purpose-based dataset/manifest/evaluation organization |
| `benchmarks/style_v3_outputs/.gitkeep` | MIGRATE | Purpose-based dataset/manifest/evaluation organization |
| `benchmarks/veed_outputs/.gitkeep` | MIGRATE | Purpose-based dataset/manifest/evaluation organization |
| `benchmarks/visual_classification_manifest.json` | MIGRATE | Purpose-based dataset/manifest/evaluation organization |
| `docs/CAPTION_STYLE_MODES.md` | MIGRATE | Merge current facts into authoritative docs; preserve unresolved references |
| `docs/CAPTION_TEMPLATE_AUTHORITY.md` | MIGRATE | Merge current facts into authoritative docs; preserve unresolved references |
| `docs/CREATIVE_ENGINE_ARCHITECTURE.md` | MIGRATE | Merge current facts into authoritative docs; preserve unresolved references |
| `docs/DAY17_DESIGN_SYSTEM_EVALUATION.md` | DELETE | Evaluation-only alternative execution path; remove callers first |
| `docs/DAY32_PLAN_BOUNDARY.md` | MIGRATE | Merge current facts into authoritative docs; preserve unresolved references |
| `docs/FONT_LIBRARY.md` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `docs/PHASE_0_OCCUPANCY_IMPLEMENTATION.md` | MIGRATE | Merge current facts into authoritative docs; preserve unresolved references |
| `docs/PHASE_1A_ANALYSIS_CACHE.md` | MIGRATE | Merge current facts into authoritative docs; preserve unresolved references |
| `docs/PHASE_1B_ANALYSIS_BUNDLE.md` | MIGRATE | Merge current facts into authoritative docs; preserve unresolved references |
| `docs/README.md` | MIGRATE | Merge current facts into authoritative docs; preserve unresolved references |
| `docs/SPATIOTEMPORAL_PLACEMENT_ARCHITECTURE.md` | MIGRATE | Merge current facts into authoritative docs; preserve unresolved references |
| `docs/SYSTEM_ARCHITECTURE.md` | MIGRATE | Merge current facts into authoritative docs; preserve unresolved references |
| `docs/assets/architecture_overview.png` | MIGRATE | Merge current facts into authoritative docs; preserve unresolved references |
| `docs/assets/asus-caption-preview.gif` | MIGRATE | Merge current facts into authoritative docs; preserve unresolved references |
| `docs/assets/creative-style-contact-sheet.png` | MIGRATE | Merge current facts into authoritative docs; preserve unresolved references |
| `docs/assets/phase-01-baseline.jpg` | MIGRATE | Merge current facts into authoritative docs; preserve unresolved references |
| `docs/assets/phase-02-v3.png` | MIGRATE | Merge current facts into authoritative docs; preserve unresolved references |
| `docs/assets/phase-03-placement.jpg` | MIGRATE | Merge current facts into authoritative docs; preserve unresolved references |
| `docs/assets/style-composer-emphasis.png` | MIGRATE | Merge current facts into authoritative docs; preserve unresolved references |
| `docs/assets/typography-profiles-showcase.jpg` | MIGRATE | Merge current facts into authoritative docs; preserve unresolved references |
| `docs/caption-design-refinement.md` | MIGRATE | Merge current facts into authoritative docs; preserve unresolved references |
| `docs/creative-planning/README.md` | MIGRATE | Merge current facts into authoritative docs; preserve unresolved references |
| `docs/podcast-placement-v1.md` | MIGRATE | Merge current facts into authoritative docs; preserve unresolved references |
| `docs/podcast-short-form/README.md` | DELETE | Retired short-form renderer; current podcast placement retained |
| `docs/subject-aware-palettes.md` | MIGRATE | Merge current facts into authoritative docs; preserve unresolved references |
| `magic_hour_subtitles.spec` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `notebooks/Magic_Hour_Dynamic_Subtitles_Demo.ipynb` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `output/pdf/Day_27_Founder_Audit_Review_Proposal.docx` | ARCHIVE-OUTSIDE-REPO | Generated report/preview; retain external copy, remove tracking |
| `output/pdf/Day_27_Founder_Audit_Review_Proposal.pdf` | ARCHIVE-OUTSIDE-REPO | Generated report/preview; retain external copy, remove tracking |
| `output/pdf/Day_27_Founder_Audit_Review_Proposal.py` | ARCHIVE-OUTSIDE-REPO | Generated report/preview; retain external copy, remove tracking |
| `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/01_veed_caption_output.png` | ARCHIVE-OUTSIDE-REPO | Generated report/preview; retain external copy, remove tracking |
| `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/02_adobe_express_editor.png` | ARCHIVE-OUTSIDE-REPO | Generated report/preview; retain external copy, remove tracking |
| `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/03_opusclip_project.png` | ARCHIVE-OUTSIDE-REPO | Generated report/preview; retain external copy, remove tracking |
| `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/04_cueframe_behind_subject_output.png` | ARCHIVE-OUTSIDE-REPO | Generated report/preview; retain external copy, remove tracking |
| `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/05_cueframe_editor_controls.png` | ARCHIVE-OUTSIDE-REPO | Generated report/preview; retain external copy, remove tracking |
| `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/06_captik_editor_templates.png` | ARCHIVE-OUTSIDE-REPO | Generated report/preview; retain external copy, remove tracking |
| `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/07_submagic_quick_presets.png` | ARCHIVE-OUTSIDE-REPO | Generated report/preview; retain external copy, remove tracking |
| `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/08_magic_hour_tom_23_56.png` | ARCHIVE-OUTSIDE-REPO | Generated report/preview; retain external copy, remove tracking |
| `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/09_veed_tom_23_56.png` | ARCHIVE-OUTSIDE-REPO | Generated report/preview; retain external copy, remove tracking |
| `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/10_matched_magic_hour_veed_sequence.png` | ARCHIVE-OUTSIDE-REPO | Generated report/preview; retain external copy, remove tracking |
| `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/11_current_magic_hour_flow.png` | ARCHIVE-OUTSIDE-REPO | Generated report/preview; retain external copy, remove tracking |
| `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/12_proposed_caption_direction.png` | ARCHIVE-OUTSIDE-REPO | Generated report/preview; retain external copy, remove tracking |
| `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/13_current_magic_hour_output_examples.png` | ARCHIVE-OUTSIDE-REPO | Generated report/preview; retain external copy, remove tracking |
| `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/13_magic_hour_portrait_output.png` | ARCHIVE-OUTSIDE-REPO | Generated report/preview; retain external copy, remove tracking |
| `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/14_magic_hour_interview_style_output.png` | ARCHIVE-OUTSIDE-REPO | Generated report/preview; retain external copy, remove tracking |
| `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/15_magic_hour_industrial_output.png` | ARCHIVE-OUTSIDE-REPO | Generated report/preview; retain external copy, remove tracking |
| `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/16_two_clip_magic_hour_veed_comparison.png` | ARCHIVE-OUTSIDE-REPO | Generated report/preview; retain external copy, remove tracking |
| `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/17_current_auto_subtitle_generator_ui.png` | ARCHIVE-OUTSIDE-REPO | Generated report/preview; retain external copy, remove tracking |
| `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/18_content_aware_ui_concept.png` | ARCHIVE-OUTSIDE-REPO | Generated report/preview; retain external copy, remove tracking |
| `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/19_competitor_evidence_board.png` | ARCHIVE-OUTSIDE-REPO | Generated report/preview; retain external copy, remove tracking |
| `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/20_current_vs_proposed_content_aware_ui.png` | ARCHIVE-OUTSIDE-REPO | Generated report/preview; retain external copy, remove tracking |
| `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/21_content_aware_product_architecture.png` | ARCHIVE-OUTSIDE-REPO | Generated report/preview; retain external copy, remove tracking |
| `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/22_page14_detailed_product_flow.png` | ARCHIVE-OUTSIDE-REPO | Generated report/preview; retain external copy, remove tracking |
| `output/pdf/README_Day_27_Founder_Report.md` | ARCHIVE-OUTSIDE-REPO | Generated report/preview; retain external copy, remove tracking |
| `outputs/font_profile_preview/bold-display-sans.png` | ARCHIVE-OUTSIDE-REPO | Generated report/preview; retain external copy, remove tracking |
| `outputs/font_profile_preview/cinematic-serif.png` | ARCHIVE-OUTSIDE-REPO | Generated report/preview; retain external copy, remove tracking |
| `outputs/font_profile_preview/clean-ui-sans.png` | ARCHIVE-OUTSIDE-REPO | Generated report/preview; retain external copy, remove tracking |
| `outputs/font_profile_preview/condensed-display.png` | ARCHIVE-OUTSIDE-REPO | Generated report/preview; retain external copy, remove tracking |
| `outputs/font_profile_preview/creator-social.png` | ARCHIVE-OUTSIDE-REPO | Generated report/preview; retain external copy, remove tracking |
| `outputs/font_profile_preview/editorial-sans.png` | ARCHIVE-OUTSIDE-REPO | Generated report/preview; retain external copy, remove tracking |
| `outputs/font_profile_preview/editorial-serif.png` | ARCHIVE-OUTSIDE-REPO | Generated report/preview; retain external copy, remove tracking |
| `outputs/font_profile_preview/elegant-serif.png` | ARCHIVE-OUTSIDE-REPO | Generated report/preview; retain external copy, remove tracking |
| `outputs/font_profile_preview/futuristic-display.png` | ARCHIVE-OUTSIDE-REPO | Generated report/preview; retain external copy, remove tracking |
| `outputs/font_profile_preview/geometric-tech.png` | ARCHIVE-OUTSIDE-REPO | Generated report/preview; retain external copy, remove tracking |
| `outputs/font_profile_preview/handwritten-accent.png` | ARCHIVE-OUTSIDE-REPO | Generated report/preview; retain external copy, remove tracking |
| `outputs/font_profile_preview/heavy-impact.png` | ARCHIVE-OUTSIDE-REPO | Generated report/preview; retain external copy, remove tracking |
| `outputs/font_profile_preview/humanist-sans.png` | ARCHIVE-OUTSIDE-REPO | Generated report/preview; retain external copy, remove tracking |
| `outputs/font_profile_preview/luxury-display.png` | ARCHIVE-OUTSIDE-REPO | Generated report/preview; retain external copy, remove tracking |
| `outputs/font_profile_preview/modern-grotesk.png` | ARCHIVE-OUTSIDE-REPO | Generated report/preview; retain external copy, remove tracking |
| `outputs/font_profile_preview/playful-rounded.png` | ARCHIVE-OUTSIDE-REPO | Generated report/preview; retain external copy, remove tracking |
| `outputs/font_profile_preview/script-elegant.png` | ARCHIVE-OUTSIDE-REPO | Generated report/preview; retain external copy, remove tracking |
| `outputs/font_profile_preview/sport-display.png` | ARCHIVE-OUTSIDE-REPO | Generated report/preview; retain external copy, remove tracking |
| `pyproject.toml` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `requirements-colab.txt` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `requirements.txt` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `scripts/__init__.py` | MIGRATE | Classify tool by purpose and update imports/path roots before move |
| `scripts/benchmark_asr_ark.py` | MIGRATE | Classify tool by purpose and update imports/path roots before move |
| `scripts/benchmark_layer5_render.py` | MIGRATE | Classify tool by purpose and update imports/path roots before move |
| `scripts/benchmark_utils.py` | MIGRATE | Classify tool by purpose and update imports/path roots before move |
| `scripts/check_benchmark_environment.py` | MIGRATE | Classify tool by purpose and update imports/path roots before move |
| `scripts/compare_chunkers.py` | MIGRATE | Classify tool by purpose and update imports/path roots before move |
| `scripts/create_caption_comparison.py` | MIGRATE | Classify tool by purpose and update imports/path roots before move |
| `scripts/creative_planning/replay_demo.py` | MIGRATE | Classify tool by purpose and update imports/path roots before move |
| `scripts/diagnose_caption_lag.py` | MIGRATE | Classify tool by purpose and update imports/path roots before move |
| `scripts/diagnose_timing.py` | MIGRATE | Classify tool by purpose and update imports/path roots before move |
| `scripts/evaluate_benchmarks.py` | MIGRATE | Classify tool by purpose and update imports/path roots before move |
| `scripts/evaluate_caption_compositions.py` | MIGRATE | Classify tool by purpose and update imports/path roots before move |
| `scripts/evaluate_caption_style_presets.py` | MIGRATE | Classify tool by purpose and update imports/path roots before move |
| `scripts/evaluate_caption_visuals.py` | MIGRATE | Classify tool by purpose and update imports/path roots before move |
| `scripts/evaluate_category_typography.py` | MIGRATE | Classify tool by purpose and update imports/path roots before move |
| `scripts/evaluate_competitor_captions.py` | MIGRATE | Classify tool by purpose and update imports/path roots before move |
| `scripts/evaluate_content_classification.py` | MIGRATE | Classify tool by purpose and update imports/path roots before move |
| `scripts/evaluate_creative_planning_v2.py` | MIGRATE | Classify tool by purpose and update imports/path roots before move |
| `scripts/evaluate_design_system.py` | DELETE | Evaluation-only alternative execution path; remove callers first |
| `scripts/evaluate_glow_readability.py` | MIGRATE | Classify tool by purpose and update imports/path roots before move |
| `scripts/evaluate_mvp_candidates.py` | MIGRATE | Classify tool by purpose and update imports/path roots before move |
| `scripts/evaluate_phrase_prominence.py` | MIGRATE | Classify tool by purpose and update imports/path roots before move |
| `scripts/evaluate_phrase_visual_quality.py` | MIGRATE | Classify tool by purpose and update imports/path roots before move |
| `scripts/evaluate_podcast_placement.py` | MIGRATE | Classify tool by purpose and update imports/path roots before move |
| `scripts/evaluate_podcast_placement_v2.py` | MIGRATE | Classify tool by purpose and update imports/path roots before move |
| `scripts/evaluate_podcast_speech.py` | MIGRATE | Classify tool by purpose and update imports/path roots before move |
| `scripts/evaluate_production_profiles.py` | MIGRATE | Classify tool by purpose and update imports/path roots before move |
| `scripts/evaluate_production_speech_baseline.py` | MIGRATE | Classify tool by purpose and update imports/path roots before move |
| `scripts/evaluate_spatiotemporal_placement.py` | MIGRATE | Classify tool by purpose and update imports/path roots before move |
| `scripts/evaluate_visual_analysis_accuracy.py` | MIGRATE | Classify tool by purpose and update imports/path roots before move |
| `scripts/evaluate_visual_classification.py` | MIGRATE | Classify tool by purpose and update imports/path roots before move |
| `scripts/generate_baselines.py` | MIGRATE | Classify tool by purpose and update imports/path roots before move |
| `scripts/generate_font_profile_previews.py` | MIGRATE | Classify tool by purpose and update imports/path roots before move |
| `scripts/generate_v2_visual_previews.py` | MIGRATE | Classify tool by purpose and update imports/path roots before move |
| `scripts/podcast_short_form/review.py` | DELETE | Retired short-form renderer; current podcast placement retained |
| `scripts/podcast_short_form/showcase.py` | DELETE | Retired short-form renderer; current podcast placement retained |
| `scripts/podcast_stability_evaluation.py` | MIGRATE | Classify tool by purpose and update imports/path roots before move |
| `scripts/preview_font_library.py` | MIGRATE | Classify tool by purpose and update imports/path roots before move |
| `scripts/register_font_library.py` | MIGRATE | Classify tool by purpose and update imports/path roots before move |
| `scripts/render_creative_comparison.py` | MIGRATE | Classify tool by purpose and update imports/path roots before move |
| `scripts/render_podcast_v2_video.py` | MIGRATE | Classify tool by purpose and update imports/path roots before move |
| `scripts/run_canonical_production_benchmark.py` | MIGRATE | Classify tool by purpose and update imports/path roots before move |
| `scripts/run_founder_showcase.py` | MIGRATE | Classify tool by purpose and update imports/path roots before move |
| `scripts/run_web.py` | MIGRATE | Classify tool by purpose and update imports/path roots before move |
| `scripts/verify_production_exports.py` | MIGRATE | Classify tool by purpose and update imports/path roots before move |
| `scripts/verify_production_occupancy_pipeline.py` | MIGRATE | Classify tool by purpose and update imports/path roots before move |
| `scripts/verify_production_path.py` | MIGRATE | Classify tool by purpose and update imports/path roots before move |
| `scripts/verify_smriti_occupancy.py` | MIGRATE | Classify tool by purpose and update imports/path roots before move |
| `scripts/verify_stage4_replay_gate.py` | MIGRATE | Classify tool by purpose and update imports/path roots before move |
| `src/_0_media/__init__.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_0_media/ffmpeg.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_0_media/identity.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_1_understanding/__init__.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_1_understanding/analysis_bundle.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_1_understanding/analysis_cache.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_1_understanding/chromatic_profile.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_1_understanding/classification_evaluation.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_1_understanding/content_classification.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_1_understanding/content_profile.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_1_understanding/occupancy/__init__.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_1_understanding/occupancy/detectors/__init__.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_1_understanding/occupancy/detectors/persistent_overlay.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_1_understanding/occupancy/detectors/source_text.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_1_understanding/occupancy/detectors/transient_card.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_1_understanding/occupancy/registry.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_1_understanding/occupancy/track.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_1_understanding/semantic_genre.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_1_understanding/vision.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_1_understanding/visual_genre.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_2_speech/__init__.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_2_speech/acronyms.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_2_speech/alignment.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_2_speech/canonical_speech.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_2_speech/caption_chunker.py` | DEFER | Active production behavior; benchmark acceptance required before consolidation |
| `src/_2_speech/caption_chunker_v2.py` | DEFER | Active production behavior; benchmark acceptance required before consolidation |
| `src/_2_speech/chunking_rules.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_2_speech/pause_analyzer.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_2_speech/prominence.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_2_speech/prosody.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_2_speech/transcript_normalizer.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_2_speech/transcription.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_3_creative/__init__.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_3_creative/creative_context.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_3_creative/creative_plan.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_3_creative/creative_plan_io.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_3_creative/creative_plan_replay.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_3_creative/design_systems/__init__.py` | DELETE | Evaluation-only alternative execution path; remove callers first |
| `src/_3_creative/design_systems/contracts.py` | DELETE | Evaluation-only alternative execution path; remove callers first |
| `src/_3_creative/design_systems/resolver.py` | DELETE | Evaluation-only alternative execution path; remove callers first |
| `src/_3_creative/motion/__init__.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_3_creative/motion/motion_sequence_plan.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_3_creative/motion/motion_style_plan.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_3_creative/palette/__init__.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_3_creative/palette/palette_registry.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_3_creative/palette/subject_palette.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_3_creative/placement/__init__.py` | DEFER | Active production behavior; benchmark acceptance required before consolidation |
| `src/_3_creative/placement/candidates.py` | DEFER | Active production behavior; benchmark acceptance required before consolidation |
| `src/_3_creative/placement/compatibility.py` | DEFER | Active production behavior; benchmark acceptance required before consolidation |
| `src/_3_creative/placement/constraints.py` | DEFER | Active production behavior; benchmark acceptance required before consolidation |
| `src/_3_creative/placement/contracts.py` | DEFER | Active production behavior; benchmark acceptance required before consolidation |
| `src/_3_creative/placement/display_intervals.py` | DEFER | Active production behavior; benchmark acceptance required before consolidation |
| `src/_3_creative/placement/engine.py` | DEFER | Active production behavior; benchmark acceptance required before consolidation |
| `src/_3_creative/placement/intent.py` | DEFER | Active production behavior; benchmark acceptance required before consolidation |
| `src/_3_creative/placement/occlusion_policy.py` | DEFER | Active production behavior; benchmark acceptance required before consolidation |
| `src/_3_creative/placement/placement.py` | DEFER | Active production behavior; benchmark acceptance required before consolidation |
| `src/_3_creative/placement/placement_policy.py` | DEFER | Active production behavior; benchmark acceptance required before consolidation |
| `src/_3_creative/placement/podcast_placement.py` | DEFER | Active production behavior; benchmark acceptance required before consolidation |
| `src/_3_creative/placement/scene.py` | DEFER | Active production behavior; benchmark acceptance required before consolidation |
| `src/_3_creative/placement/scoring.py` | DEFER | Active production behavior; benchmark acceptance required before consolidation |
| `src/_3_creative/placement/temporal.py` | DEFER | Active production behavior; benchmark acceptance required before consolidation |
| `src/_3_creative/planning/__init__.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_3_creative/planning/caption_analysis.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_3_creative/planning/caption_treatment_director.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_3_creative/planning/creative_plan_compiler.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_3_creative/planning/creative_planning/__init__.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_3_creative/planning/creative_planning/context.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_3_creative/planning/creative_planning/contracts.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_3_creative/planning/creative_planning/planner.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_3_creative/planning/creative_planning/provider.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_3_creative/planning/creative_planning/rendering.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_3_creative/planning/creative_planning/runtime.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_3_creative/semantics/__init__.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_3_creative/semantics/creative_profile.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_3_creative/semantics/phrase_prominence.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_3_creative/semantics/semantic_rules.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_3_creative/style/__init__.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_3_creative/style/caption_style_presets.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_3_creative/style/handwritten_treatments.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_3_creative/style/podcast_short_form.py` | DELETE | Retired short-form renderer; current podcast placement retained |
| `src/_3_creative/style/presets.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_3_creative/style/readability.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_3_creative/style/redline_treatments.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_3_creative/style/serif_occlusion.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_3_creative/style/serif_subject.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_3_creative/style/serif_treatments.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_3_creative/style/stacked_treatments.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_3_creative/style/style_library.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_3_creative/style/style_profiles.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_3_creative/style/style_resolver.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_3_creative/style/style_selector.py` | DELETE | Trivial resolver bridge; migrate callers |
| `src/_3_creative/style/styles.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_3_creative/style/template_adaptation.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_3_creative/style/template_registry.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_3_creative/style/visual_style_plan.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_3_creative/typography/__init__.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_3_creative/typography/display_text.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_3_creative/typography/font_profiles.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_3_creative/typography/typography.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_4_layout/__init__.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_4_layout/balanced_stack.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_4_layout/caption_composition.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_4_layout/constraints.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_4_layout/contrast_adapter.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_4_layout/design_system_layout.py` | DELETE | Evaluation-only alternative execution path; remove callers first |
| `src/_4_layout/geometry.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_4_layout/layout.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_4_layout/line_breaking.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_4_layout/temporal.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_4_layout/text_measurement.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_5_render/__init__.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_5_render/compositor.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_5_render/export.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/_5_render/renderer.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/__init__.py` | MIGRATE | Remove module alias injection and eager imports |
| `src/__main__.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/acronyms.py` | DELETE | Physical compatibility shim; migrate all imports first |
| `src/caption_chunker.py` | DELETE | Physical compatibility shim; migrate all imports first |
| `src/caption_chunker_v2.py` | DELETE | Physical compatibility shim; migrate all imports first |
| `src/chunking_rules.py` | DELETE | Physical compatibility shim; migrate all imports first |
| `src/classification_evaluation.py` | DELETE | Physical compatibility shim; migrate all imports first |
| `src/cli.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/core/__init__.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/core/caption_rows.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/core/contracts.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/core/design_system_execution.py` | DELETE | Evaluation-only alternative execution path; remove callers first |
| `src/core/models.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/core/pipeline_support.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/pause_analyzer.py` | DELETE | Physical compatibility shim; migrate all imports first |
| `src/pipeline.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/podcast_short_form.py` | DELETE | Physical compatibility shim; migrate all imports first |
| `src/qa/__init__.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/qa/metrics.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `src/transcript_normalizer.py` | DELETE | Physical compatibility shim; migrate all imports first |
| `src/vision.py` | DELETE | Physical compatibility shim; migrate all imports first |
| `tests/conftest.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/fixtures/tom_holland_words.json` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/speech/test_prominence.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_acoustic_timing.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_adaptive_placement.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_ai_defaults.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_analysis_bundle.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_analysis_cache.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_audit_fixes.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_balanced_stack.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_benchmarks.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_canonical_speech.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_caption_comparison.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_caption_composition.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_caption_design_refinement.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_caption_intelligence.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_caption_style_presets.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_caption_visual_evaluation.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_classification_evaluation.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_content_classification.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_content_format_routing.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_content_profile.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_contrast_policy_enforcement.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_creative_context.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_creative_director_v2.py` | MIGRATE | Keep meaningful coverage; semantic test naming only after behavior audit |
| `tests/test_creative_plan_compiler.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_creative_plan_contract.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_creative_plan_cutover.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_creative_plan_execution.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_creative_plan_io.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_creative_plan_replay.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_creative_plan_stage5_audit.py` | MIGRATE | Keep meaningful coverage; semantic test naming only after behavior audit |
| `tests/test_creative_planning.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_creative_production.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_creative_v11.py` | MIGRATE | Keep meaningful coverage; semantic test naming only after behavior audit |
| `tests/test_cut_tail_trimming.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_design_systems.py` | DELETE | Evaluation-only alternative execution path; remove callers first |
| `tests/test_export_validation_gate.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_font_library.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_font_profiles.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_handwritten_hero.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_headline_alpha.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_inline_accent.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_landscape_containment.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_layer4_layout.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_layer5_render.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_local_readability.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_monochrome_microtype.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_motion_intelligence_stage3.py` | MIGRATE | Keep meaningful coverage; semantic test naming only after behavior audit |
| `tests/test_motion_sequence_planner.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_motion_style_plan.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_occupancy_track.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_palette_registry.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_phase3_placement.py` | MIGRATE | Keep meaningful coverage; semantic test naming only after behavior audit |
| `tests/test_phase4_occlusion.py` | MIGRATE | Keep meaningful coverage; semantic test naming only after behavior audit |
| `tests/test_phrase_accumulation.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_phrase_chunker_v2.py` | MIGRATE | Keep meaningful coverage; semantic test naming only after behavior audit |
| `tests/test_phrase_prominence.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_pipeline.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_pipeline_integration.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_pipeline_visual_palette_flow.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_placement_compatibility.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_placement_contracts.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_placement_evaluation.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_placement_policy.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_placement_preferences.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_placement_temporal.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_podcast_format.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_podcast_placement.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_podcast_short_form.py` | DELETE | Retired short-form renderer; current podcast placement retained |
| `tests/test_podcast_speech_evaluation.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_podcast_stability.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_podcast_v1_1.py` | MIGRATE | Keep meaningful coverage; semantic test naming only after behavior audit |
| `tests/test_podcast_v2.py` | MIGRATE | Keep meaningful coverage; semantic test naming only after behavior audit |
| `tests/test_production_configuration.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_production_path_audit.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_production_profile_evaluation.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_redline_kinetic.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_regressions.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_renderer_semantic_purity.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_resolved_caption_composition.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_resolved_divider.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_semantic_genre.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_semantic_safe_reveal.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_serif_headline_blocks.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_serif_rail.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_serif_subject.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_source_text_occupancy.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_spatiotemporal_candidates.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_spatiotemporal_engine.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_speech_anchored_timing.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_stacked_condensed.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_style_profiles.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_style_resolution.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_style_v1.py` | MIGRATE | Keep meaningful coverage; semantic test naming only after behavior audit |
| `tests/test_style_v2.py` | MIGRATE | Keep meaningful coverage; semantic test naming only after behavior audit |
| `tests/test_style_v3.py` | MIGRATE | Keep meaningful coverage; semantic test naming only after behavior audit |
| `tests/test_subject_palette.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_subtitle_modes.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_template_registry.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_text_blending.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_transcript_normalizer.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_typography.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_typography_architecture.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_vision.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_visual_classification_evaluation.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_visual_genre.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_visual_style_plan.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_web_server.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `tests/test_word_reveal_timing.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `web/app.css` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `web/app.js` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `web/index.html` | KEEP | Current source, asset, fixture or project configuration; preserve by default |
| `web/server.py` | KEEP | Current source, asset, fixture or project configuration; preserve by default |

## Tracked binary inventory

| Path | Bytes |
|---|---:|
| `output/pdf/Day_27_Founder_Audit_Review_Proposal.pdf` | 12318574 |
| `output/pdf/Day_27_Founder_Audit_Review_Proposal.docx` | 8100041 |
| `assets/fonts/Mochiy_Pop_One/MochiyPopOne-Regular.ttf` | 4840984 |
| `assets/fonts/Hachi_Maru_Pop/HachiMaruPop-Regular.ttf` | 4378804 |
| `assets/fonts/Rampart_One/RampartOne-Regular.ttf` | 3644956 |
| `assets/fonts/Yusei_Magic/YuseiMagic-Regular.ttf` | 3134812 |
| `docs/assets/phase-02-v3.png` | 2544445 |
| `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/14_magic_hour_interview_style_output.png` | 2421478 |
| `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/08_magic_hour_tom_23_56.png` | 2390502 |
| `docs/assets/asus-caption-preview.gif` | 1998446 |
| `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/16_two_clip_magic_hour_veed_comparison.png` | 1832147 |
| `benchmarks/reports/layer3_placement_data/editorial_compositing/asus_product_cutout.png` | 1643606 |
| `benchmarks/reports/layer3_placement_data/editorial_compositing/tom_holland_cutout.png` | 1516382 |
| `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/18_content_aware_ui_concept.png` | 1425355 |
| `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/10_matched_magic_hour_veed_sequence.png` | 1349629 |
| `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/09_veed_tom_23_56.png` | 1237524 |
| `benchmarks/reports/layer3_placement_data/editorial_compositing/smriti_mandhana_cutout.png` | 1207996 |
| `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/05_cueframe_editor_controls.png` | 1142578 |
| `assets/fonts/Cormorant_Garamond/CormorantGaramond-VariableFont_wght.ttf` | 1023468 |
| `assets/fonts/Inter/Inter-Italic-VariableFont_opsz,wght.ttf` | 904532 |
| `docs/assets/creative-style-contact-sheet.png` | 879565 |
| `docs/assets/style-composer-emphasis.png` | 875346 |
| `assets/fonts/Inter/Inter-VariableFont_opsz,wght.ttf` | 874708 |
| `assets/fonts/Unbounded/Unbounded-VariableFont_wght.ttf` | 776996 |
| `docs/assets/architecture_overview.png` | 776995 |
| `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/04_cueframe_behind_subject_output.png` | 759603 |
| `assets/fonts/Montserrat/Montserrat-Italic-VariableFont_wght.ttf` | 701156 |
| `assets/fonts/Montserrat/Montserrat-VariableFont_wght.ttf` | 688600 |
| `assets/fonts/Cormorant_Garamond/static/CormorantGaramond-Medium.ttf` | 666868 |
| `assets/fonts/Cormorant_Garamond/static/CormorantGaramond-SemiBold.ttf` | 666700 |
| `assets/fonts/Cormorant_Garamond/static/CormorantGaramond-Regular.ttf` | 666632 |
| `assets/fonts/Cormorant_Garamond/static/CormorantGaramond-Light.ttf` | 665964 |
| `assets/fonts/Cormorant_Garamond/static/CormorantGaramond-Bold.ttf` | 665952 |
| `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/19_competitor_evidence_board.png` | 657590 |
| `assets/fonts/Cormorant_Garamond/CormorantGaramond-Italic-VariableFont_wght.ttf` | 640236 |
| `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/13_current_magic_hour_output_examples.png` | 597172 |
| `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/06_captik_editor_templates.png` | 580759 |
| `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/20_current_vs_proposed_content_aware_ui.png` | 575383 |
| `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/15_magic_hour_industrial_output.png` | 567461 |
| `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/13_magic_hour_portrait_output.png` | 553428 |
| `assets/fonts/Kalam/Kalam-Bold.ttf` | 460872 |
| `benchmarks/reports/layer3_placement_data/debug_visualizations/tom_holland_social_anxiety_01_cap_12_bottom-center-safe.jpg` | 455672 |
| `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/02_adobe_express_editor.png` | 452723 |
| `assets/fonts/Great_Vibes/GreatVibes-Regular.ttf` | 445300 |
| `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/03_opusclip_project.png` | 437940 |
| `assets/fonts/Kalam/Kalam-Light.ttf` | 437488 |
| `assets/fonts/Kalam/Kalam-Regular.ttf` | 427336 |
| `assets/fonts/Unbounded/static/Unbounded-ExtraBold.ttf` | 421608 |
| `assets/fonts/Unbounded/static/Unbounded-Black.ttf` | 417616 |
| `assets/fonts/Cormorant_Garamond/static/CormorantGaramond-MediumItalic.ttf` | 407796 |
| `assets/fonts/Cormorant_Garamond/static/CormorantGaramond-SemiBoldItalic.ttf` | 407684 |
| `assets/fonts/Cormorant_Garamond/static/CormorantGaramond-Italic.ttf` | 407488 |
| `assets/fonts/Cormorant_Garamond/static/CormorantGaramond-BoldItalic.ttf` | 407444 |
| `assets/fonts/Fraunces/Fraunces-Italic-VariableFont_SOFT,WONK,opsz,wght.ttf` | 407304 |
| `assets/fonts/Cormorant_Garamond/static/CormorantGaramond-LightItalic.ttf` | 407240 |
| `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/17_current_auto_subtitle_generator_ui.png` | 404202 |
| `benchmarks/reports/layer3_placement_data/debug_visualizations/tom_holland_social_anxiety_01_cap_0_bottom-center-safe.jpg` | 373250 |
| `assets/fonts/Unbounded/static/Unbounded-Bold.ttf` | 371320 |
| `assets/fonts/Unbounded/static/Unbounded-SemiBold.ttf` | 370168 |
| `assets/fonts/Unbounded/static/Unbounded-Medium.ttf` | 368608 |
| `assets/fonts/Unbounded/static/Unbounded-Light.ttf` | 365904 |
| `assets/fonts/Unbounded/static/Unbounded-Regular.ttf` | 364892 |
| `assets/fonts/Unbounded/static/Unbounded-ExtraLight.ttf` | 363272 |
| `assets/fonts/Fraunces/Fraunces-VariableFont_SOFT,WONK,opsz,wght.ttf` | 357632 |
| `assets/fonts/Inter/static/Inter_18pt-ExtraBoldItalic.ttf` | 349064 |
| `assets/fonts/Inter/static/Inter_28pt-ExtraBoldItalic.ttf` | 348944 |
| `assets/fonts/Inter/static/Inter_24pt-ExtraBoldItalic.ttf` | 348896 |
| `assets/fonts/Inter/static/Inter_18pt-BlackItalic.ttf` | 348712 |
| `assets/fonts/Inter/static/Inter_24pt-BlackItalic.ttf` | 348612 |
| `assets/fonts/Inter/static/Inter_28pt-BlackItalic.ttf` | 348608 |
| `assets/fonts/Montserrat/static/Montserrat-ExtraBoldItalic.ttf` | 348532 |
| `assets/fonts/Montserrat/static/Montserrat-BlackItalic.ttf` | 348396 |
| `assets/fonts/Inter/static/Inter_18pt-BoldItalic.ttf` | 348184 |
| `assets/fonts/Inter/static/Inter_28pt-BoldItalic.ttf` | 348088 |
| `assets/fonts/Inter/static/Inter_24pt-BoldItalic.ttf` | 347948 |
| `assets/fonts/Inter/static/Inter_18pt-SemiBoldItalic.ttf` | 347760 |
| `assets/fonts/Inter/static/Inter_24pt-SemiBoldItalic.ttf` | 347616 |
| `assets/fonts/Inter/static/Inter_18pt-ExtraLightItalic.ttf` | 347452 |
| `assets/fonts/Inter/static/Inter_28pt-SemiBoldItalic.ttf` | 347380 |
| `assets/fonts/Inter/static/Inter_24pt-ExtraLightItalic.ttf` | 347352 |
| `assets/fonts/Inter/static/Inter_18pt-LightItalic.ttf` | 347316 |
| `assets/fonts/Inter/static/Inter_24pt-LightItalic.ttf` | 347300 |
| `assets/fonts/Inter/static/Inter_28pt-ExtraLightItalic.ttf` | 347268 |
| `assets/fonts/Inter/static/Inter_28pt-LightItalic.ttf` | 347092 |
| `assets/fonts/Inter/static/Inter_24pt-MediumItalic.ttf` | 347000 |
| `assets/fonts/Inter/static/Inter_28pt-ThinItalic.ttf` | 346980 |
| `assets/fonts/Inter/static/Inter_24pt-ThinItalic.ttf` | 346976 |
| `assets/fonts/Inter/static/Inter_18pt-ThinItalic.ttf` | 346916 |
| `assets/fonts/Inter/static/Inter_28pt-MediumItalic.ttf` | 346900 |
| `assets/fonts/Inter/static/Inter_18pt-MediumItalic.ttf` | 346884 |
| `assets/fonts/Inter/static/Inter_24pt-Italic.ttf` | 346580 |
| `assets/fonts/Inter/static/Inter_28pt-Italic.ttf` | 346528 |
| `assets/fonts/Inter/static/Inter_18pt-Italic.ttf` | 346480 |
| `assets/fonts/Inter/static/Inter_18pt-ExtraBold.ttf` | 345008 |
| `assets/fonts/Inter/static/Inter_18pt-Black.ttf` | 344820 |
| `assets/fonts/Inter/static/Inter_24pt-ExtraBold.ttf` | 344800 |
| `assets/fonts/Inter/static/Inter_24pt-Black.ttf` | 344764 |
| `assets/fonts/Inter/static/Inter_28pt-ExtraBold.ttf` | 344692 |
| `assets/fonts/Inter/static/Inter_28pt-Black.ttf` | 344676 |
| `assets/fonts/Inter/static/Inter_18pt-Bold.ttf` | 344152 |
| `assets/fonts/Montserrat/static/Montserrat-ExtraBold.ttf` | 344052 |
| `assets/fonts/Inter/static/Inter_24pt-Bold.ttf` | 344032 |
| `assets/fonts/Inter/static/Inter_28pt-Bold.ttf` | 343972 |
| `assets/fonts/Inter/static/Inter_18pt-SemiBold.ttf` | 343828 |
| `assets/fonts/Inter/static/Inter_18pt-Light.ttf` | 343704 |
| `assets/fonts/Inter/static/Inter_24pt-SemiBold.ttf` | 343640 |
| `assets/fonts/Inter/static/Inter_18pt-ExtraLight.ttf` | 343532 |
| `assets/fonts/Inter/static/Inter_24pt-ExtraLight.ttf` | 343516 |
| `assets/fonts/Inter/static/Inter_24pt-Light.ttf` | 343440 |
| `assets/fonts/Montserrat/static/Montserrat-Black.ttf` | 343296 |
| `assets/fonts/Inter/static/Inter_28pt-SemiBold.ttf` | 343244 |
| `assets/fonts/Inter/static/Inter_18pt-Medium.ttf` | 343200 |
| `assets/fonts/Inter/static/Inter_28pt-ExtraLight.ttf` | 343184 |
| `assets/fonts/Inter/static/Inter_28pt-Light.ttf` | 343092 |
| `assets/fonts/Inter/static/Inter_18pt-Thin.ttf` | 343088 |
| `assets/fonts/Inter/static/Inter_24pt-Thin.ttf` | 342944 |
| `assets/fonts/Inter/static/Inter_24pt-Medium.ttf` | 342936 |
| `assets/fonts/Inter/static/Inter_28pt-Thin.ttf` | 342904 |
| `assets/fonts/Inter/static/Inter_28pt-Medium.ttf` | 342808 |
| `assets/fonts/Inter/static/Inter_24pt-Regular.ttf` | 342732 |
| `assets/fonts/Inter/static/Inter_18pt-Regular.ttf` | 342680 |
| `assets/fonts/Inter/static/Inter_28pt-Regular.ttf` | 342484 |
| `assets/fonts/Montserrat/static/Montserrat-BoldItalic.ttf` | 342016 |
| `assets/fonts/Montserrat/static/Montserrat-SemiBoldItalic.ttf` | 339028 |
| `assets/fonts/Montserrat/static/Montserrat-LightItalic.ttf` | 337208 |
| `assets/fonts/Montserrat/static/Montserrat-Italic.ttf` | 337132 |
| `assets/fonts/Montserrat/static/Montserrat-MediumItalic.ttf` | 337092 |
| `assets/fonts/Montserrat/static/Montserrat-ExtraLightItalic.ttf` | 336808 |
| `assets/fonts/Montserrat/static/Montserrat-ThinItalic.ttf` | 336148 |
| `assets/fonts/Montserrat/static/Montserrat-Bold.ttf` | 335788 |
| `assets/fonts/Montserrat/static/Montserrat-SemiBold.ttf` | 333988 |
| `assets/fonts/Montserrat/static/Montserrat-Regular.ttf` | 330948 |
| `assets/fonts/Montserrat/static/Montserrat-Light.ttf` | 330888 |
| `assets/fonts/Montserrat/static/Montserrat-Medium.ttf` | 330872 |
| `assets/fonts/Montserrat/static/Montserrat-ExtraLight.ttf` | 330488 |
| `assets/fonts/Montserrat/static/Montserrat-Thin.ttf` | 329864 |
| `benchmarks/reports/layer3_placement_data/editorial_compositing/asus_product_text_behind.jpg` | 328506 |
| `benchmarks/reports/layer3_placement_data/editorial_compositing/asus_product_outline.jpg` | 317404 |
| `assets/fonts/Exo_2/Exo2-VariableFont_wght.ttf` | 303260 |
| `assets/fonts/Exo_2/Exo2-Italic-VariableFont_wght.ttf` | 301716 |
| `assets/fonts/Playfair_Display/PlayfairDisplay-VariableFont_wght.ttf` | 301576 |
| `assets/fonts/Playfair_Display/PlayfairDisplay-Italic-VariableFont_wght.ttf` | 280660 |
| `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/01_veed_caption_output.png` | 276418 |
| `benchmarks/reports/layer3_placement_data/editorial_compositing/tom_holland_outline.jpg` | 275857 |
| `benchmarks/reports/layer3_placement_data/editorial_compositing/tom_holland_text_behind.jpg` | 248894 |
| `benchmarks/reports/layer3_placement_data/editorial_compositing/smriti_mandhana_outline.jpg` | 240156 |
| `benchmarks/reports/layer3_placement_data/editorial_compositing/smriti_mandhana_text_behind.jpg` | 239936 |
| `assets/fonts/Allura/Allura-Regular.ttf` | 234288 |
| `assets/models/face_detection_yunet_2023mar.onnx` | 232589 |
| `docs/assets/typography-profiles-showcase.jpg` | 217389 |
| `docs/assets/phase-03-placement.jpg` | 210112 |
| `assets/fonts/Italianno/Italianno-Regular.ttf` | 205440 |
| `outputs/font_profile_preview/editorial-sans.png` | 198193 |
| `outputs/font_profile_preview/script-elegant.png` | 196856 |
| `assets/fonts/Playfair_Display/static/PlayfairDisplay-SemiBold.ttf` | 193832 |
| `assets/fonts/Playfair_Display/static/PlayfairDisplay-Medium.ttf` | 193784 |
| `assets/fonts/Playfair_Display/static/PlayfairDisplay-Bold.ttf` | 193720 |
| `assets/fonts/Playfair_Display/static/PlayfairDisplay-ExtraBold.ttf` | 193688 |
| `assets/fonts/Playfair_Display/static/PlayfairDisplay-Black.ttf` | 193608 |
| `benchmarks/reports/layer3_placement_data/debug_visualizations/asus_product_tech_cap_13_bottom-center-safe.jpg` | 193568 |
| `assets/fonts/Playfair_Display/static/PlayfairDisplay-Regular.ttf` | 193380 |
| `assets/fonts/Playfair_Display/static/PlayfairDisplay-SemiBoldItalic.ttf` | 178528 |
| `assets/fonts/Playfair_Display/static/PlayfairDisplay-ExtraBoldItalic.ttf` | 178460 |
| `assets/fonts/Playfair_Display/static/PlayfairDisplay-MediumItalic.ttf` | 178452 |
| `assets/fonts/Playfair_Display/static/PlayfairDisplay-BoldItalic.ttf` | 178436 |
| `assets/fonts/Playfair_Display/static/PlayfairDisplay-Italic.ttf` | 177972 |
| `assets/fonts/Playfair_Display/static/PlayfairDisplay-BlackItalic.ttf` | 177924 |
| `assets/fonts/Black_Ops_One/BlackOpsOne-Regular.ttf` | 163904 |
| `benchmarks/reports/layer3_placement_data/debug_visualizations/podcast_interview_01_cap_0_bottom-center-safe.jpg` | 161589 |
| `assets/fonts/Anton/Anton-Regular.ttf` | 161588 |
| `assets/fonts/Fredoka/Fredoka-VariableFont_wdth,wght.ttf` | 157744 |
| `benchmarks/reports/layer3_placement_data/debug_visualizations/podcast_interview_01_cap_0_lower-right.jpg` | 157403 |
| `benchmarks/reports/layer3_placement_data/debug_visualizations/asus_product_tech_cap_0_bottom-center-safe.jpg` | 154600 |
| `assets/fonts/Exo_2/static/Exo2-SemiBoldItalic.ttf` | 151568 |
| `assets/fonts/Exo_2/static/Exo2-ExtraBold.ttf` | 151540 |
| `assets/fonts/Exo_2/static/Exo2-ExtraBoldItalic.ttf` | 151528 |
| `assets/fonts/Exo_2/static/Exo2-Bold.ttf` | 151520 |
| `assets/fonts/Exo_2/static/Exo2-SemiBold.ttf` | 151516 |
| `assets/fonts/Exo_2/static/Exo2-Medium.ttf` | 151496 |
| `assets/fonts/Exo_2/static/Exo2-MediumItalic.ttf` | 151468 |
| `assets/fonts/Exo_2/static/Exo2-BoldItalic.ttf` | 151456 |
| `outputs/font_profile_preview/handwritten-accent.png` | 151456 |
| `assets/fonts/Exo_2/static/Exo2-LightItalic.ttf` | 151436 |
| `assets/fonts/Bungee_Inline/BungeeInline-Regular.ttf` | 151416 |
| `assets/fonts/Exo_2/static/Exo2-BlackItalic.ttf` | 151416 |
| `assets/fonts/Exo_2/static/Exo2-Light.ttf` | 151396 |
| `assets/fonts/Exo_2/static/Exo2-Regular.ttf` | 151388 |
| `outputs/font_profile_preview/luxury-display.png` | 151371 |
| `assets/fonts/Exo_2/static/Exo2-ExtraLightItalic.ttf` | 151368 |
| `assets/fonts/Exo_2/static/Exo2-Black.ttf` | 151344 |
| `assets/fonts/Exo_2/static/Exo2-Italic.ttf` | 151336 |
| `assets/fonts/Exo_2/static/Exo2-ExtraLight.ttf` | 151324 |
| `assets/fonts/Exo_2/static/Exo2-ThinItalic.ttf` | 151144 |
| `assets/fonts/Exo_2/static/Exo2-Thin.ttf` | 151096 |
| `docs/assets/phase-01-baseline.jpg` | 150133 |
| `assets/fonts/Pinyon_Script/PinyonScript-Regular.ttf` | 148956 |
| `outputs/font_profile_preview/modern-grotesk.png` | 147287 |
| `outputs/font_profile_preview/humanist-sans.png` | 145697 |
| `outputs/font_profile_preview/playful-rounded.png` | 143379 |
| `outputs/font_profile_preview/clean-ui-sans.png` | 143239 |
| `outputs/font_profile_preview/creator-social.png` | 143162 |
| `outputs/font_profile_preview/editorial-serif.png` | 140366 |
| `outputs/font_profile_preview/bold-display-sans.png` | 137046 |
| `outputs/font_profile_preview/heavy-impact.png` | 136361 |
| `outputs/font_profile_preview/geometric-tech.png` | 135580 |
| `outputs/font_profile_preview/cinematic-serif.png` | 134762 |
| `outputs/font_profile_preview/elegant-serif.png` | 134543 |
| `assets/fonts/Space_Grotesk/SpaceGrotesk-VariableFont_wght.ttf` | 134112 |
| `assets/fonts/Dancing_Script/DancingScript-VariableFont_wght.ttf` | 130480 |
| `assets/fonts/Cinzel/Cinzel-VariableFont_wght.ttf` | 126348 |
| `assets/fonts/Bungee/Bungee-Regular.ttf` | 118080 |
| `assets/fonts/Rubik_Mono_One/RubikMonoOne-Regular.ttf` | 117132 |
| `outputs/font_profile_preview/futuristic-display.png` | 116955 |
| `assets/fonts/Alex_Brush/AlexBrush-Regular.ttf` | 115420 |
| `outputs/font_profile_preview/condensed-display.png` | 114870 |
| `outputs/font_profile_preview/sport-display.png` | 114483 |
| `benchmarks/reports/layer3_placement_data/debug_visualizations/podcast_interview_01_cap_15_bottom-center-safe.jpg` | 113270 |
| `assets/fonts/Outfit/Outfit-VariableFont_wght.ttf` | 110572 |
| `benchmarks/reports/layer3_placement_data/debug_visualizations/podcast_interview_01_cap_15_lower-left.jpg` | 108127 |
| `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/07_submagic_quick_presets.png` | 106810 |
| `assets/fonts/League_Spartan/LeagueSpartan-VariableFont_wght.ttf` | 94268 |
| `assets/fonts/Bangers/Bangers-Regular.ttf` | 92468 |
| `assets/fonts/Space_Grotesk/static/SpaceGrotesk-Light.ttf` | 86612 |
| `assets/fonts/Space_Grotesk/static/SpaceGrotesk-Medium.ttf` | 86612 |
| `assets/fonts/Space_Grotesk/static/SpaceGrotesk-Regular.ttf` | 86588 |
| `assets/fonts/Space_Grotesk/static/SpaceGrotesk-SemiBold.ttf` | 86572 |
| `assets/fonts/Fraunces/static/Fraunces_72pt_Soft-SemiBoldItalic.ttf` | 86564 |
| `assets/fonts/Fraunces/static/Fraunces_72pt_SuperSoft-SemiBoldItalic.ttf` | 86556 |
| `assets/fonts/Space_Grotesk/static/SpaceGrotesk-Bold.ttf` | 86516 |
| `assets/fonts/Fraunces/static/Fraunces_72pt_SuperSoft-LightItalic.ttf` | 86464 |
| `assets/fonts/Fraunces/static/Fraunces_72pt-SemiBoldItalic.ttf` | 86456 |
| `assets/fonts/Fraunces/static/Fraunces_72pt_Soft-BoldItalic.ttf` | 86456 |
| `assets/fonts/Fraunces/static/Fraunces_72pt_SuperSoft-Italic.ttf` | 86436 |
| `assets/fonts/Fraunces/static/Fraunces_72pt_Soft-LightItalic.ttf` | 86432 |
| `assets/fonts/Fraunces/static/Fraunces_72pt_Soft-Italic.ttf` | 86428 |
| `assets/fonts/Fraunces/static/Fraunces_72pt_Soft-BlackItalic.ttf` | 86424 |
| `assets/fonts/Fraunces/static/Fraunces_72pt-BlackItalic.ttf` | 86408 |
| `assets/fonts/Fraunces/static/Fraunces_72pt-BoldItalic.ttf` | 86396 |
| `assets/fonts/Fraunces/static/Fraunces_72pt_SuperSoft-BoldItalic.ttf` | 86388 |
| `assets/fonts/Fraunces/static/Fraunces_72pt-Italic.ttf` | 86368 |
| `assets/fonts/Fraunces/static/Fraunces_72pt-LightItalic.ttf` | 86336 |
| `assets/fonts/Fraunces/static/Fraunces_72pt_SuperSoft-ThinItalic.ttf` | 86328 |
| `assets/fonts/Fraunces/static/Fraunces_72pt_SuperSoft-BlackItalic.ttf` | 86324 |
| `assets/fonts/Fraunces/static/Fraunces_72pt_Soft-ThinItalic.ttf` | 86300 |
| `assets/fonts/Fraunces/static/Fraunces_72pt-ThinItalic.ttf` | 86152 |
| `assets/fonts/Dancing_Script/static/DancingScript-Medium.ttf` | 81480 |
| `assets/fonts/Dancing_Script/static/DancingScript-SemiBold.ttf` | 81460 |
| `assets/fonts/Dancing_Script/static/DancingScript-Bold.ttf` | 81420 |
| `assets/fonts/Dancing_Script/static/DancingScript-Regular.ttf` | 81140 |
| `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/21_content_aware_product_architecture.png` | 80195 |
| `assets/fonts/Cinzel/static/Cinzel-ExtraBold.ttf` | 77128 |
| `assets/fonts/Cinzel/static/Cinzel-Black.ttf` | 77076 |
| `assets/fonts/Cinzel/static/Cinzel-Bold.ttf` | 77060 |
| `assets/fonts/Cinzel/static/Cinzel-SemiBold.ttf` | 77012 |
| `assets/fonts/Cinzel/static/Cinzel-Medium.ttf` | 76920 |
| `assets/fonts/Cinzel/static/Cinzel-Regular.ttf` | 76640 |
| `assets/fonts/Permanent_Marker/PermanentMarker-Regular.ttf` | 73620 |
| `assets/fonts/Fraunces/static/Fraunces_72pt-Black.ttf` | 72684 |
| `assets/fonts/Fraunces/static/Fraunces_72pt-Bold.ttf` | 72676 |
| `assets/fonts/Fraunces/static/Fraunces_72pt_Soft-Black.ttf` | 72656 |
| `assets/fonts/Fraunces/static/Fraunces_72pt_Soft-SemiBold.ttf` | 72656 |
| `assets/fonts/Fraunces/static/Fraunces_72pt-SemiBold.ttf` | 72644 |
| `assets/fonts/Fraunces/static/Fraunces_72pt_Soft-Bold.ttf` | 72640 |
| `assets/fonts/Fraunces/static/Fraunces_72pt_SuperSoft-Bold.ttf` | 72640 |
| `assets/fonts/Fraunces/static/Fraunces_72pt_SuperSoft-SemiBold.ttf` | 72628 |
| `assets/fonts/Fraunces/static/Fraunces_72pt_Soft-Regular.ttf` | 72608 |
| `assets/fonts/Fraunces/static/Fraunces_72pt_SuperSoft-Black.ttf` | 72608 |
| `assets/fonts/Fraunces/static/Fraunces_72pt_SuperSoft-Regular.ttf` | 72596 |
| `assets/fonts/Fraunces/static/Fraunces_72pt_Soft-Light.ttf` | 72592 |
| `assets/fonts/Fraunces/static/Fraunces_72pt_SuperSoft-Light.ttf` | 72592 |
| `assets/fonts/Fraunces/static/Fraunces_72pt-Regular.ttf` | 72576 |
| `assets/fonts/Fraunces/static/Fraunces_72pt-Light.ttf` | 72480 |
| `assets/fonts/Fraunces/static/Fraunces_72pt_SuperSoft-Thin.ttf` | 72352 |
| `assets/fonts/Fraunces/static/Fraunces_72pt_Soft-Thin.ttf` | 72312 |
| `assets/fonts/Fraunces/static/Fraunces_72pt-Thin.ttf` | 72240 |
| `assets/fonts/DM_Serif_Display/DMSerifDisplay-Regular.ttf` | 72212 |
| `assets/fonts/DM_Serif_Display/DMSerifDisplay-Italic.ttf` | 70332 |
| `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/22_page14_detailed_product_flow.png` | 64757 |
| `assets/fonts/Abril_Fatface/AbrilFatface-Regular.ttf` | 58448 |
| `assets/fonts/League_Spartan/static/LeagueSpartan-ExtraBold.ttf` | 57908 |
| `assets/fonts/League_Spartan/static/LeagueSpartan-Black.ttf` | 57780 |
| `assets/fonts/League_Spartan/static/LeagueSpartan-Bold.ttf` | 57708 |
| `assets/fonts/League_Spartan/static/LeagueSpartan-SemiBold.ttf` | 57620 |
| `assets/fonts/League_Spartan/static/LeagueSpartan-ExtraLight.ttf` | 57552 |
| `assets/fonts/League_Spartan/static/LeagueSpartan-Medium.ttf` | 57540 |
| `assets/fonts/League_Spartan/static/LeagueSpartan-Regular.ttf` | 57536 |
| `assets/fonts/League_Spartan/static/LeagueSpartan-Light.ttf` | 57532 |
| `assets/fonts/League_Spartan/static/LeagueSpartan-Thin.ttf` | 57532 |
| `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/11_current_magic_hour_flow.png` | 55853 |
| `assets/fonts/Outfit/static/Outfit-SemiBold.ttf` | 55492 |
| `assets/fonts/Outfit/static/Outfit-Bold.ttf` | 55392 |
| `assets/fonts/Outfit/static/Outfit-Black.ttf` | 55372 |
| `assets/fonts/Outfit/static/Outfit-ExtraBold.ttf` | 55308 |
| `assets/fonts/Outfit/static/Outfit-ExtraLight.ttf` | 54936 |
| `assets/fonts/Outfit/static/Outfit-Regular.ttf` | 54912 |
| `assets/fonts/Outfit/static/Outfit-Light.ttf` | 54856 |
| `assets/fonts/Outfit/static/Outfit-Medium.ttf` | 54820 |
| `assets/fonts/Outfit/static/Outfit-Thin.ttf` | 54580 |
| `output/pdf/Day_27_Magic_Hour_Audit_Review_Proposal_Figures/12_proposed_caption_direction.png` | 54010 |
| `assets/fonts/Fredoka/static/Fredoka_SemiExpanded-Regular.ttf` | 50400 |
| `assets/fonts/Fredoka/static/Fredoka_SemiExpanded-SemiBold.ttf` | 50392 |
| `assets/fonts/Fredoka/static/Fredoka_SemiExpanded-Medium.ttf` | 50388 |
| `assets/fonts/Fredoka/static/Fredoka_Expanded-SemiBold.ttf` | 50372 |
| `assets/fonts/Fredoka/static/Fredoka_Expanded-Regular.ttf` | 50348 |
| `assets/fonts/Fredoka/static/Fredoka_Expanded-Medium.ttf` | 50276 |
| `assets/fonts/Fredoka/static/Fredoka_SemiExpanded-Light.ttf` | 50240 |
| `assets/fonts/Fredoka/static/Fredoka_SemiCondensed-Regular.ttf` | 50236 |
| `assets/fonts/Fredoka/static/Fredoka_SemiExpanded-Bold.ttf` | 50204 |
| `assets/fonts/Fredoka/static/Fredoka_Expanded-Light.ttf` | 50176 |
| `assets/fonts/Fredoka/static/Fredoka_SemiCondensed-Medium.ttf` | 50172 |
| `assets/fonts/Fredoka/static/Fredoka_SemiCondensed-Light.ttf` | 50100 |
| `assets/fonts/Fredoka/static/Fredoka_Expanded-Bold.ttf` | 50096 |
| `assets/fonts/Fredoka/static/Fredoka_SemiCondensed-SemiBold.ttf` | 50092 |
| `assets/fonts/Fredoka/static/Fredoka-Regular.ttf` | 50004 |
| `assets/fonts/Fredoka/static/Fredoka-Medium.ttf` | 49932 |
| `assets/fonts/Fredoka/static/Fredoka-SemiBold.ttf` | 49900 |
| `assets/fonts/Fredoka/static/Fredoka-Light.ttf` | 49884 |
| `assets/fonts/Fredoka/static/Fredoka_SemiCondensed-Bold.ttf` | 49880 |
| `assets/fonts/Fredoka/static/Fredoka_Condensed-Medium.ttf` | 49800 |
| `assets/fonts/Fredoka/static/Fredoka_Condensed-Regular.ttf` | 49772 |
| `assets/fonts/Fredoka/static/Fredoka-Bold.ttf` | 49748 |
| `assets/fonts/Fredoka/static/Fredoka_Condensed-SemiBold.ttf` | 49728 |
| `assets/fonts/Fredoka/static/Fredoka_Condensed-Light.ttf` | 49656 |
| `assets/fonts/Fredoka/static/Fredoka_Condensed-Bold.ttf` | 49516 |
| `assets/fonts/Audiowide/Audiowide-Regular.ttf` | 47676 |
| `assets/fonts/Chewy/Chewy-Regular.ttf` | 40212 |
| `assets/fonts/Orbitron/Orbitron-VariableFont_wght.ttf` | 38548 |
| `assets/fonts/Russo_One/RussoOne-Regular.ttf` | 37480 |
| `docs/CAPTION_TEMPLATE_AUTHORITY.md` | 33927 |
| `assets/fonts/Lilita_One/LilitaOne-Regular.ttf` | 26828 |
| `assets/fonts/Orbitron/static/Orbitron-Medium.ttf` | 24752 |
| `assets/fonts/Orbitron/static/Orbitron-SemiBold.ttf` | 24732 |
| `assets/fonts/Orbitron/static/Orbitron-Regular.ttf` | 24716 |
| `assets/fonts/Orbitron/static/Orbitron-ExtraBold.ttf` | 24696 |
| `assets/fonts/Orbitron/static/Orbitron-Bold.ttf` | 24668 |
| `assets/fonts/Orbitron/static/Orbitron-Black.ttf` | 23392 |
| `benchmarks/reports/layer3_placement_data/editorial_compositing/tom_holland_mask.png` | 9360 |
| `benchmarks/reports/layer3_placement_data/editorial_compositing/smriti_mandhana_mask.png` | 8787 |
| `benchmarks/reports/layer3_placement_data/editorial_compositing/asus_product_mask.png` | 3118 |

## Exact staged sequence

0. Complete inventory, capture clean baseline and representative deterministic template frames.
1. Migrate alias imports, module attribute imports and mock targets; remove shims and alias map; full suite/startup checks.
2A. Remove historical public naming where independent of serialized fields; retain behavior-sensitive contracts until proven. 2B. Defer renderer branch consolidation if baseline regressions prevent proof.
3. Separate current selectable IDs from serialized legacy data, preserving snapshot replay. Defer category preset migration where it changes active default styling.
4. Remove evaluation-only design systems, config, conditional orchestration, script/tests and reference docs.
5. Remove retired short-form renderer and reference scripts/tests; retain podcast format/placement contracts.
6. Inline trivial style-selector bridge and validate category routing.
7. Reorganize benchmark manifests and reviews; archive generated data; update consumers.
8. Archive tracked output artifacts outside repo and ignore generated directories.
9. Move active scripts by purpose and update roots/imports/docs; remove only proven historical tools.
10. Consolidate current architecture/templates/benchmarking/placement documentation and migrate links.
11. Rename current regression tests semantically; remove only assertions for deleted subsystems.
12. Compare chunkers on dedicated asset inputs; defer if segmentation/timing equivalence is not established.
13. Compare placement engines on dedicated asset inputs; defer without full acceptance evidence.
14. Full suite, CLI/web/import checks, canonical benchmark, seven smoke renders, replay and frame comparisons; final change ledger/statistics.

## Target structure

```text
assets/
benchmarks/{datasets,manifests,competitor,evaluations,generated}/
docs/{ARCHITECTURE,TEMPLATES,BENCHMARKING,FONT_LIBRARY,PLACEMENT}.md
scripts/{benchmark,diagnostics,maintenance,showcase}/
scripts/run_web.py
src/{_0_media,_1_understanding,_2_speech,_3_creative,_4_layout,_5_render,core}/
src/{pipeline,cli,__main__,__init__}.py
tests/
web/
```

## Risks / stop conditions

A baseline failure must be reported, not hidden by deleting coverage. Legacy preset values in serialized style snapshots are not equivalent to current template aliases; mapping them blindly can restyle old plans. Normal and older renderer branches remain behavior-sensitive. Script relocation affects sys.path, local imports, fixtures and subprocess module invocations. Never evaluate benchmarks/inputs videos. No HQ work, Auto Designer, dependency upgrades, automatic commits or pushes. Unproven migrations are DEFERRED.
