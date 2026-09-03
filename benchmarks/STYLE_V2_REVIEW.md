# MAGIC_HOUR_STYLE_V2 convergence review

Implemented on `codex/style-v2`, based on the existing `veed-benchmark` V1 commit
`51afa58`. V2 remains opt-in; no product default or V1 definition was overwritten.

1. **Visual problems found.** V1 displayed long blocks, selected weak fallback
   heroes, centered enlarged serif glyphs vertically instead of sharing a
   baseline, and used more prominent stroke/onset changes. Portrait wrapping
   could strand words. The highest-impact improvements are shorter grouping,
   selective emphasis, stable typography, and restrained contrast treatment.

2. **Files changed.**

   - `magic_hour_subtitles/typography.py`: font registry, pairs, strict resolver, and deterministic metadata.
   - `magic_hour_subtitles/styles.py`: V2 pair selection, visual definition, and compatibility adapter.
   - `magic_hour_subtitles/models.py`: opt-in flags, semantic candidate, opacity.
   - `magic_hour_subtitles/caption_analysis.py`: conservative semantic candidate.
   - `magic_hour_subtitles/caption_chunker.py`: compact opt-in grouping, local
     phrase repair, preservation of joined numeric tokens.
   - `magic_hour_subtitles/layout.py`: balanced wrapping, actual-role slots,
     shared baselines, bounded monotonic micro-states.
   - `magic_hour_subtitles/renderer.py`: baseline rendering and soft shadow.
   - `magic_hour_subtitles/pipeline.py`: V2 integration and occlusion guard.
   - `magic_hour_subtitles/compositor.py`: direct-call V2 occlusion guard.
   - `scripts/generate_baselines.py`: V2 paths/CLI and phase logging.
   - `scripts/evaluate_benchmarks.py`: V2 reports/comparisons and wider label.
   - `scripts/benchmark_utils.py`: selected hero and compositing metadata.
   - `tests/test_style_v2.py` and `tests/test_typography.py`: visual, registry, validation, and integration coverage.
   - `benchmarks/README.md` and this review: usage and measured results.

3. **Exact V2 parameters.** `font_pair="modern_editorial"`; Montserrat ExtraBold primary and Instrument Serif Italic highlight;
   white `#FFFFFF` for every word; normal scale `1.00`; editorial scale `1.12`;
   active delta `0.025`; editorial limit `1`. Automatic font size is rounded
   `height * 0.047` landscape or `height * 0.037` portrait, capped by an explicitly
   smaller requested size. Existing portrait margins and two-line limits remain.
   Word-space multiplier: `0.92`. Interline gap: rounded `font_size * 0.18`,
   added to measured mixed-font ink height. Outline: `#141414`, rounded
   `font_size * 0.028`, clamped to 1–3 px. Shadow: black, alpha `115/255`, offset
   rounded `font_size * 0.025`, clamped to 1–3 px (portrait cap 2 px); Gaussian
   blur radius `font_size * 0.035`, rounded to two decimals.

   | Clip | Font | Resting serif size | Outline | Shadow offset | Blur |
   | --- | ---: | ---: | ---: | ---: | ---: |
   | Tom, 1886×1060 | 50 px | 56 px | 1 px | 1 px | 1.75 px |
   | Excavator, 480×854 | 32 px | 36 px | 1 px | 1 px | 1.12 px |

4. **Animation.** For word slots at least 180 ms: `1.000 / 94%` for 50 ms,
   `1.0125 / 98%` for the next 50 ms, then `1.025 / 100%` through the slot.
   Serif words use the same additive delta above `1.12`. Slots of 100–180 ms
   use onset plus settled states; shorter slots skip animation. No overshoot,
   bounce, per-frame renderer, negative durations, or next-word crossings.

5. **Typography/grouping.** Four-word target, up to six to preserve phrases;
   punctuation and pause boundaries retained. Wrapping balances legal line
   breaks. Actual role and animation widths reserve local slots, including
   italic overhang; unanimated short words reserve no animation expansion.
   Serif and sans share a baseline. All neighbors remain fixed during onset.
   Whisper's split `14` / `,000` tokens stay together as `14,000`.

6. **Segmentation.** V2 forces `behind_subject=False` before planning; it skips
   occlusion decisions and never requests foreground restoration. The compositor
   independently enforces this for direct calls. Existing sampled vision masks
   still inform smart placement. No segmentation model/code was removed or added.

7. **Hero semantics.** One candidate or none. Explicit numeric magnitude and
   tone triggers outrank lexical content candidates; nearby contrast can boost
   the content target. Content candidates require at least seven characters,
   keyword eligibility, and exclusion from function/filler/generic-word lists.
   Ties use lexical specificity and word order, so local line fitting agrees
   with transcript-wide analysis. This is a conservative lexical heuristic,
   not a syntactic model. No arbitrary fallback or function-word question cue.
   V1 keeps its original candidate. V2 selected heroes in 7/32 Tom captions and
   16/25 excavator captions.

8. **Verification.** Full suite: **173 tests passed**. Pair validation covers missing pairs, font keys/files, invalid scales, deterministic metadata, explicit pair overrides, and both consumers. V1 pixel snapshot unchanged.
   Actual benchmark audit confirms identical V1/V2 words and timestamps,
   positive micro-state durations, bounded word transitions, stable slots,
   at most two lines, caption widths inside the safe area, and zero occlusion
   events. Both V2 MP4s and both comparisons fully decode through FFmpeg with
   `-xerror`. SHA-256 hashes confirm all six baseline/V1/Veed videos unchanged.
   Evidence: `reports/media/style_v2_tests.log` and `style_v2_audit.json`.

9. **Outputs/metadata.** `style_v2_outputs/<id>.mp4` and
   `metadata/<id>_style_v2.json` for both benchmark IDs.

10. **Comparisons.** `reports/media/<id>_style_v2_comparison.mp4`, labelled
    `MAGIC HOUR STYLE V2 | Veed`. Reports use the `_style_v2.md` suffix.

11. **Runtime, seconds.** These are recorded full-pipeline times; comparison
    encoding is separate. Historical runs were not controlled for environment
    or cache state, so the differences are observations, not an isolated speedup.

    | Clip | Baseline | V1 | V2 |
    | --- | ---: | ---: | ---: |
    | Tom | 155.22 | 132.04 | 111.25 |
    | Excavator | 75.37 | 169.42 | 37.26 |

    Both final comparisons: **20.57 seconds**. The current CUDA runtime lacks
    `cublas64_12.dll`; runs used the existing `small.en` CPU/int8 fallback and
    cached models in offline mode. The requested model configuration and
    transcription code are unchanged. Separate clip processes avoided a stall
    after reusing the failed CUDA model. Both transcripts exactly match V1.

12. **Tradeoffs/regressions.** No test, transcript, or preserved-artifact
    regressions found. Smaller groups produce more caption changes: Tom 24→32,
    excavator 23→25. Average words/caption: 5.62→4.22 and 4.43→4.08. Micro-captions:
    0→0 and 1→0. Placement changes: 3→2 and 4→4. A thin serif is inherently less
    dense than ExtraBold on busy imagery. Existing source captions remain visible.

13. **Git scope.** Thirteen existing files modified, plus the typography registry, V2 and typography test files, and
    this review. Generated video/metadata/QA files remain ignored. No commit or
    push performed. No transcription, model, placement-planner, UI, or dependency
    source changes.

14. **Remaining Veed gap.** Sampled full-resolution frames show cleaner blocks,
    better font alignment, less aggressive outlines, and fewer arbitrary italics.
    V2 is substantially closer in typography. Veed still tends toward shorter
    phrases and placement nearer the speaker; our content-aware anchors can sit
    farther away. Unpunctuated speech still produces imperfect phrase boundaries.
    The excavator source already contains colored burned-in captions, so neither
    output is a clean single-caption-layer comparison. Inspection covered sampled
    video frames and state invariants, not a blinded real-time viewer study;
    complete perceptual parity is not established.
