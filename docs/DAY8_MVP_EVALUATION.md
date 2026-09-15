# Day 8: rendered subtitle MVP decision

Date: 2026-09-09. Production baseline inspected: `56c95a6`.

**Decision:** use V3, `inline` composition, an existing category typography preset,
one existing semantic hero at most, and speech-anchored reveals with the existing
30 ms offset. Keep `two-line-balanced` as a deliberate option for dense portrait
captions. Do not make hero isolation or EditCompiler camera-cut offsets subtitle
defaults. This is a measured candidate, **not release acceptance**: the numeric
alignment crash and grouping defects below must be addressed.

The runnable finalist is `MVP_inline` in the evaluation script. The machine-readable
decision is [day8_mvp_candidate.json](day8_mvp_candidate.json). Full local measurement
records and the complete media inventory are in
[outputs/day8/measurements.md](../outputs/day8/measurements.md) and
[measurements.json](../outputs/day8/measurements.json).

## A. Repository assessment

The actual production path is:

1. `pipeline.run_pipeline` resolves style and obtains source metadata. V3 decodes
   the original audio through `faster-whisper`; legacy paths can extract MP3.
2. `speech.transcription.transcribe` produces word timestamps. An optional
   `speech.alignment.align_to_script` corrects supplied text.
3. English V3 calls `speech.alignment.align_words` using the pinned Wav2Vec2 CTC
   model and restores the audio stream offset. Raw ASR and aligned bounds are
   retained separately. Other languages retain ASR with a warning.
4. `normalize_transcript_words` merges known acronyms. **It currently runs after
   alignment and does not normalize split numeric tokens.**
5. Optional transcript/visual classification feeds existing fusion and style
   selection. Manual category and explicit choices have precedence. Classification
   is unnecessary for this controlled study and is disabled.
6. Default V3 uses `chunk_words`, phrase-boundary refinement, font-aware line
   fitting, and micro-caption merging. The opt-in dynamic-programming
   `caption_chunker_v2.phrase_chunk_words` exists; it is not the default and was not
   introduced as another variable today.
7. `analyze_captions` selects tone, expressions, semantic candidates and
   `v3_hero_index`. It ranks content using existing vocabulary, length, frequency,
   phrase landing and duration. The opening-word override can supersede semantics.
8. `display_text` supplies formatted tokens and spacing. `LayoutEngine` owns
   composition, reserved full-caption geometry, shared font measurements, wrapping
   and safe fallback. Typography registry/presets own font roles and optical scales.
9. `LayoutEngine.build_dynamic_states` creates progressive V3 word reveals and
   within-word animation states. It holds previously revealed captions until the
   next reveal, and the final caption to EOF.
10. `SubtitleRenderer` draws the measured glyph runs. `compositor.compose` writes
    PNG states, millisecond-resolution concat timing, an alpha video and the final
    FFmpeg composite, with source audio. V3 produces at least 30 fps.

EditCompiler V1/V2 are **separate evaluation scripts**, not a stage in this subtitle
path. V2 shifts camera cuts and draws whole decision transcripts in its own Pillow
overlay. Its 140–250 ms camera offsets must not become word-reveal offsets.
Recomputing the existing Friends plan produced offsets **216.8, 250, 210, 0 and
160 ms** at the five semantic boundaries. See
[edit_compiler_scope.json](../outputs/day8/edit_compiler_scope.json). The existing
[V1/V2 comparison](../outputs/edit_compiler_v2/friends_41_53/v1_vs_v2.mp4) remains a
camera-edit experiment, not evidence of word-level subtitle synchronization.

Reused entry points include `generate_baselines.py`, `evaluate_benchmarks.py`,
`evaluate_caption_visuals.py`, `evaluate_caption_compositions.py`,
`evaluate_caption_style_presets.py`, `evaluate_category_typography.py`,
`render_prosody_ab.py`, and the creative-planner/compiler reports. Previous prosody
experiments can vary reveal durations without moving alignment; pitch/fusion were
not added to the candidate because their value was not established by this study.

What was missing was a small shared-plan candidate runner, measurements tied to
those candidates, and evidence about encoded rather than only planned timing.
Those are the evaluation-only additions. No production module or dependency changed.

## B. Files added

| File | Purpose |
|---|---|
| `scripts/evaluate_mvp_candidates.py` | Shared production planning, bounded candidate selection, existing rendering/comparison helpers, timing/raster/decode diagnostics, optional encoded timing witness, and measured report inventory. |
| `benchmarks/day8_mvp_manifest.json` | Five controlled benchmark excerpts plus one clean narrative finalist validation; exact source references, durations, presets and source-caption caveats. |
| `benchmarks/day8_bucket_transcript.txt` | Evaluation workaround through the existing supplied-transcript API: spells the existing benchmark's `14 ,000` as `fourteen thousand`, then runs fresh acoustic alignment. Intentionally window-truncated to match the 12.0s sample duration (ending on "there"). |
| `tests/test_mvp_candidate_evaluation.py` | Seven focused tests for selection, invariants, repeated words, deliberate early/missing states, mixed-policy continuity and missing tail-frame extraction. |
| `docs/DAY8_MVP_EVALUATION.md` | Assessment, evidence, decisions and Day 9 priorities. |
| `docs/day8_mvp_candidate.json` | Machine-readable candidate, category choices, exclusions and acceptance blockers. |

Generated media/JSON/JPEG/logs are under the existing ignored `outputs/day8/` and
`.tmp/day8*` conventions. No weights, media, debug artifacts or dependencies are
added to Git. No commit or push was made.

## C. Evaluation design

One production planning pass per excerpt creates shared aligned words and caption
groups. It uses V3, default greedy phrase polish, fixed `bottom-center-safe`, 10%
horizontal and 5% vertical margins, and a two-line limit. It bypasses final compose
only while capturing diagnostics; rendering then uses the real compositor.
All four candidates preserve those word objects, grouping and hero selection.
The evaluator asserts plan immutability. Geometry is rebuilt using the existing
font-aware engine, with complete next-caption context.

| Candidate | Composition | Typography | Timing | Isolates |
|---|---|---|---|---|
| A `A_baseline` | `inline` | V3 `veed_script`: Montserrat Bold + Allura | Speech-anchored, 0 ms, animation off | Static reference using the strongest supported renderer, **not the CLI's legacy default**. |
| B `B_composition` | `two-line-balanced` for captions with 4+ words; otherwise inline | Same as A | Same as A | Composition only. |
| C `C_typography` | Same eligibility as B | Existing category preset | Same as A | Existing typography treatment, including size, color, shadow and glow. |
| D `D_full` | Same as B | Same as C | Existing preset animation; speech-anchored +30 ms | Timing/animation bundle only. |
| E `MVP_inline` | `inline` | Same as C/D | Same as D | Finalist: checks whether extra forced line breaks should actually ship. |

All candidates disable the source's optional 600 ms opening fade, hold placement
fixed and disable occlusion. These are shared controls, not an evaluated claim
that every source must have no fade. Preset selection is manual evaluation context,
not a claim that classification chose the right category.

Composition boards use actual captions: the shortest, longest, and up to two
eligible semantic-hero captions per clip. Balanced is considered only for 4+
words; hero policies only for 3–6 words with a selected hero. `INLINE`,
`HERO_SECOND_LINE`, `HERO_CENTERED` and `TWO_LINE_BALANCED` still use the production
layout/fallback logic. Requested and resolved policies are both saved. In
particular, `hero-second-line` at opening hero index zero can resolve to balanced;
that is not evidence that hero isolation succeeded.

The supplemental `story_clean` excerpt uses only the finalist. It was added after
seeing source-caption overlap in Friends; it is a clean-context validation, not
another full parameter sweep or a controlled typography preference comparison.

## D. Tests and validation

Run from the repository root in PowerShell:

```powershell
$env:HF_HUB_OFFLINE='1'
$env:PYTHONIOENCODING='utf-8'
.venv/Scripts/python.exe -m unittest discover -s tests -q
.venv/Scripts/python.exe -m unittest discover -s tests -p test_mvp_candidate_evaluation.py -v
.venv/Scripts/python.exe -m scripts.evaluate_mvp_candidates --manifest benchmarks/day8_mvp_manifest.json --video-id tom --video-id asus --video-id bucket --video-id friends --video-id minecraft
.venv/Scripts/python.exe -m scripts.evaluate_mvp_candidates --manifest benchmarks/day8_mvp_manifest.json --candidate MVP_inline --timing-witness
.venv/Scripts/python.exe -m scripts.evaluate_mvp_candidates --manifest benchmarks/day8_mvp_manifest.json --summarize-only
```

Initial existing suite: **598 passed**. After the first six new tests: **604
passed**. The final suite and seventh regression test are recorded in the final
validation record. Expected negative-test argparse, invalid-video and mocked
fallback messages occur in the suite; they are not hidden test failures.

All main candidate/comparison videos are fully decoded with PyAV; dimensions,
frame counts, monotonic video PTS and audio extent are saved. Every main subtitle
state is rasterized and checked against safe margins and frame edges. This checks
encoding and measured geometry, not subjective contrast against every background.

The optional timing witness is a separate diagnostic video. It adds a 12-bit state
marker in the corner, uses the same source, state timeline, renderer and compositor,
then decodes each output frame to recover actual word membership. It does not use
OCR or confuse source captions with generated captions. Ordinary comparison
videos have no marker. Skipped animation microstates are allowed; early/missing
words are reported. This is stronger than a state-only timestamp assertion, but
does not establish that the ASR/CTC estimate is the true spoken onset.

One evaluation bug was found and fixed: FFmpeg can succeed without writing a still
when the requested time is beyond the final VFR picture but before container EOF.
The evaluator now falls back to the last decoded picture and writes atomically.
The Friends render completed; its failed board extraction was recovered. The
production numeric-alignment failure remains a separately documented P0.

## E. Rendered outputs

All paths below are relative to `D:/magic-hour-intern/outputs/day8/`.
Each of `tom/`, `asus/`, `bucket/`, `friends/`, and `minecraft/` contains:

| Exact filename | What it demonstrates |
|---|---|
| `A_baseline.mp4` / `B_composition.mp4` / `C_typography.mp4` / `D_full.mp4` | The four controlled configurations above. |
| `A_baseline_vs_B_composition.mp4` | Same typography/timing; composition only. |
| `B_composition_vs_C_typography.mp4` | Same composition/timing; typography treatment. |
| `C_typography_vs_D_full.mp4` | Same composition/typography; animation and +30 ms offset. |
| `MVP_inline.mp4` | The general finalist with category typography. |
| `D_full_vs_MVP_inline.mp4` | Forced balanced eligibility versus inline finalist. |
| `MVP_inline_timing_witness.mp4` | Encoded-timing diagnostic copy with state marker. |
| `source.mp4`, `words.json`, `evaluation.json`, candidate JSON files | Exact excerpt, fresh alignment provenance, resolved styles/layouts and diagnostics. |
| `candidates.jpg`, `MVP_inline.jpg`, `composition/composition.jpg` | Inspected frames and selected-policy boards; full-resolution component PNGs are also present. |

Additional outputs:

- `story_clean/MVP_inline.mp4` and its timing witness: ten seconds of serious
  personal-story footage, starting at source 10 s, without word-caption overlap.
- `tom/C_zero_offset_timing_witness.mp4` and `timing_zero_offset_control.json`:
  the encoded zero-offset control that affected the timing decision.
- `tom/micro_timing_strip.jpg` and `asus/micro_timing_strip.jpg`: inspected
  consecutive encoded frames around the hero onsets “feeling” and “Zephyrus.”
- `measurements.json`: descriptive measures and exact MP4 paths, sizes and SHA-256
  hashes. `measurements.md` provides clickable links to every output.

The five main excerpts cover **59.78 requested source seconds, 205 aligned words
and 55 captions**. Their artifacts preserve actual probed duration rather than
pretending requested trim length equals container duration. Source resolutions
and frame rates are retained before the existing V3 output resampling. Two-up
comparisons reuse the existing 720-pixel-high FFmpeg helper and left audio.

## F. Findings

### Composition

**Inline is the strongest general default.** It allows natural font-aware wrapping;
it does not mean “force every caption onto one line.” In the interview, forcing
balanced composition makes six of eight captions multiline, versus two with
the finalist. In Friends the corresponding counts are eight of nine versus two.
“more than a memory” needs no isolated hero line. “I could / say all” is an
unnecessary visual break in addition to the existing grouping issue.

Balanced remains useful when a portrait caption already needs wrapping. ASUS
“This is the brand / new” improves to “This is the / brand new.” The general
finalist is therefore not an assertion that inline wins every caption. The
measured portrait tradeoff is:

| Clip | D balanced multiline captions / isolated single-word lines | E inline multiline captions / isolated single-word lines |
|---|---:|---:|
| ASUS | 8 / 4 | 6 / 6 |
| Bucket | 10 / 4 | 10 / 6 |
| Tom | 6 / 0 | 2 / 2 |
| Friends | 8 / 1 | 2 / 2 |

These are descriptions, not readability scores. A hero on its own can be
intentional. Content grouping matters more than minimizing either count.

`hero-centered` can turn a six-word phrase into three lines even when the outer
layout is configured for two. It also puts “I'd” or “This” in a disproportionately
prominent position. Keep it opt-in for reviewed title/reveal moments; do not ship
it as a general subtitle policy. `hero-second-line` sometimes has a useful
landing, but a hero at the opening falls back and it can separate weak content.
No new automatic selector was built.

Vertical changes reflect reserved whole-caption geometry, not within-caption
reflow. Inline is **not universally more vertically stable**: the Tom finalist's
largest successive block-top change is 50 px, versus 28 px for balanced. The
decision favors fewer unnecessary line breaks while preserving safe placement.

### Typography and heroes

Category typography is the clearest output improvement. `tech-premium` replaces
the large Allura “Zephyrus” with a compact Rajdhani hero, allowing “Zephyrus Duo.”
to stay on one line. `clean-editorial` provides a legible serif emphasis for
“feeling”; the educational preset makes “engineers” visually distinct without
script letterforms. Gaming's Anton hierarchy is more legible than script over
busy gameplay, but existing source captions contaminate that comparison.

Hero selection is frequent enough: the five main clips have **35 heroes in 55
captions** (Tom 6/8, ASUS 7/12, Bucket 9/12, Friends 8/9, Minecraft 5/14). There is
no evidence that increasing hero frequency would improve the MVP. All variants
keep the same selected hero, so comparisons isolate treatment rather than a new
semantic algorithm.

Known weaknesses are concrete: forced opening heroes include “I'd,” “This,”
“That,” and “Every.” Friends selects “second” in “disappears for a second,” rather
than the more meaningful “disappears.” “inside” and “closest” show the limitations
of lexical ranking. Short captions such as “a comedian” already read well and do
not need structural hero isolation. Keep one-or-zero semantic emphasis and avoid
amplifying weak choices with centered hero composition. Vocabulary redesign is
not justified today; removing the forced opening exception and checking these
few misses is a bounded P1 follow-up. The measured finalist still retains that
production opening exception; this limitation is explicit.

### Timing and rendering

All five main A–D evaluations had **zero planned early/missing words, zero safe
margin violations and zero main-candidate line-limit violations**. This was
confirmed again for the inline finalists. Frame-edge checks did not find clipped
subtitle ink. Alignment objects and cut points were not retimed by composition or
typography changes.

The zero-offset encoded control on Tom produced 18 nominally early word onsets,
with a maximum lead of **13.5 ms**. Six of those leads were only 0.167 ms; all were
subframe. This is a real transport/quantization observation, not evidence that a
viewer noticed desynchronization. It is still a reason not to replace the existing
30 ms offset with zero based only on perfect planned timestamps.

The +30 ms finalist had **zero encoded early or missing words across the 205 main
words**, with delays approximately **14–48 ms** relative to alignment. Witness
markers decoded without invalid frames. The frame strips show previous words
staying fixed while the new word fades in; “Zephyrus” is absent before onset and
fades in after it, with no change to the next word's speech boundary.

`is_current` can remain true past a word's acoustic end during a pause/final hold.
This is recorded separately. V3's glyph color is selected by font role, not that
flag; a held spoken word is not a future-word highlight. No early active-word
state was detected in the recommended encoded outputs. Very short CTC spans and
repeated words are retained; the renderer shortens/skips animation instead of
advancing their onsets. The candidate preserves final hold to EOF; long silent
outros were not validated as a product preference.

The +30 ms offset and preset animation are a bundled comparison. The test does
not isolate which animation duration is best, and it does not establish that
micro-animation improves subjective reading preference. It establishes a usable,
bounded existing behavior with safer encoded timing than the zero-offset control.

### Limitations that matter

- The numeric ASR token `,000` crashes ordinary English V3 alignment. Evaluation
  succeeded only after the explicitly recorded supplied-transcript workaround.
- Grouping splits “fourteen / thousand,” “all / of my brothers,” and awkward
  connector phrases. Typography cannot repair caption membership.
- ASUS has one alignment score below .1; Bucket has one; Minecraft has ten of
  48 words below .1. Several gameplay warnings concern internal repeated
  “where do I go” speech. Scores are review signals, not calibrated correctness
  probabilities. Renderer timing relative to CTC is verified; actual acoustic
  accuracy and transcription correctness are not independently human-audited.
- Friends, Bucket and Minecraft include burned-in source text. The especially
  overlapping Friends result cannot support a clean-layout beauty claim. No
  removal/inpainting was attempted. The clean story supplement addresses part of
  this gap without inventing synthetic speech.
- Some excerpts end mid-utterance (e.g. Bucket ends at 12 s on “there”). Their final words/holds are boundary checks,
  not evidence of natural sentence ending. The full original videos were not
  rendered in this pass.
- Visual judgments come from inspected rendered frames, composition boards and
  timed frame strips; this was not a blinded preference study or a listening panel.

## G. Current MVP candidate

General configuration, using actual existing values:

```text
renderer/style_version = v3
composition = inline
general typography = clean-editorial
primary = Inter-Medium.ttf
hero = PlayfairDisplay-Bold.ttf
hero scale = 1.22; hero color = #F7E7CE; editorial_word_limit = 1
hero selection = existing v3_hero_index (including current opening exception)
speech_anchored_reveal = true
perceptual_word_offset_ms = 30
enable_animation = true
caption_enter_enabled = true
caption_enter_duration_ms = 240
word_reveal_duration_ms = 140
highlight_reveal_duration_ms = 180
placement = bottom-center-safe
margin_x = round(width * 0.10); margin_y = round(height * 0.05)
max_lines = 2
smart_placement = false; behind_subject = false
opening_fade_duration_ms = 0
phrase_aware_chunking = false (existing greedy phrase polish)
auto_classify_content = false in this candidate evaluation
```

| Content | Existing preset | Primary / hero | Hero scale | Entrance / word / hero ms | Composition recommendation |
|---|---|---|---:|---:|---|
| Interview / general | `clean-editorial` | Inter Medium / Playfair Display Bold | 1.22 | 240 / 140 / 180 | Inline; balance an already wrapped awkward phrase manually. |
| Product / tech | `tech-premium` | Space Grotesk Medium / Rajdhani Bold | 1.27 | 180 / 110 / 150 | Inline general; D's eligible balanced option is useful for dense portrait copy. |
| Educational | `educational-focus` | Inter Medium / Montserrat ExtraBold | 1.18 | 220 / 130 / 160 | Same portrait exception; numeric grouping repair comes first. |
| Cinematic / serious story | `cinematic-minimal` | Manrope Medium / Instrument Serif Italic | 1.24 | 320 / 180 / 220 | Inline; category-wide preference provisional. |
| Gaming / social | `social-punch` | Poppins SemiBold / Anton | 1.40 | 140 / 80 / 110 | Inline; source-caption and fast-speech review required before acceptance. |

These category choices are manually recommended existing presets, not an inferred
automatic classification result. Keep normal primary text when no hero qualifies.
Existing composition safety falls back through balanced/inline as implemented by
the layout engine; do not bypass it. Missing preset assets use the existing font
category fallback, with metadata; no new font substitution was introduced. Keep
the current explicit alignment error rather than silently inventing timing.

Disable as general MVP defaults: hero-centered/hero-isolation policies, EditCompiler
camera retiming for subtitles, experimental prosody/pitch/fusion, behind-subject
effects and automatic placement movement. They are not deleted from the repository.
Unvalidated categories/languages should not inherit a claimed acceptance result.

## H. Remaining blockers

| Priority | Issue | Required outcome |
|---|---|---|
| **P0** | Split numeric tokens can crash alignment. | Normalize/merge number fragments before acoustic alignment while preserving ASR provenance; rerender the original Bucket source without a supplied transcript. |
| **P0** | Important phrases/numeric units cross caption boundaries. | Repair concrete grouping cases using existing chunker mechanisms; retain word order and acoustic cut points. |
| **P0 acceptance gate** | Low-confidence fast-speech alignment has not been independently checked. | Review the flagged gameplay/internal onsets against audio; correct confirmed errors and rerun encoded-onset checks. A CTC-relative pass alone is insufficient. |
| **P1** | Forced weak opener, lexical hero misses, excessive hero frequency in story. | Remove/restrict opening exception; review “disappears / second” and similar concrete misses. No new semantic system. |
| **P1** | Natural inline wrapping can leave orphans; blanket balanced over-splits. | Validate a narrow wrap-only choice or keep manual balanced override. Reuse measured geometry. |
| **P1** | Cinematic/gaming preference and long final holds need clean full-length review. | Use clean sources, listen/watch normal-speed outputs, and decide any hold cap from evidence. |
| **P2** | More fusion, pitch routing, new style families, camera-edit compiler integration. | Defer until the P0/P1 output passes. |

## I. Day 9 recommendation

Fix the numeric normalization/alignment crash and the associated numeric/phrase
grouping first. Then review the flagged fast-speech words against real audio and
rerender these same candidates on the full clean source videos. Keep the typography
and timing choices stable while doing that. If those gates pass, spend the remaining
time on the forced opening hero and a small number of wrapping misses. Do not start
another classifier, fusion experiment or architecture migration.
