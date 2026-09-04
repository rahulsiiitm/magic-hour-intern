# Codebase audit — 3 September 2026

## Remediation update

The findings below describe the original audit snapshot. The subsequent fix pass implemented:

- Millisecond PNG-concat timestamps and VFR overlay encoding, verified through actual final-video decoding at 24, 30, and 60 FPS.
- Hard pause boundaries for initial chunking and micro-merging, including single-word/connector cases.
- Unset-versus-explicit V3 configuration values; false/zero overrides now survive pipeline resolution. Zero animation durations produce valid settled states.
- Field-preserving transcript correction; interpolated script tokens retain their source interval/confidence separately from assigned alignment times.
- Consistent aligned-onset selection, retained rendered ASR metadata, corrected requested timing diagnostics, and entrance metadata preservation during timeline normalization.
- V2 visual snapshots separated from newly added diagnostic fields; both original pixel and visual-state hashes pass.
- Correct V3 hero-word reporting, null baseline-movement status when landscape has no fixed baseline, and acoustic metadata in benchmark word records.
- A vision-result cache limited to 128 MiB of array payload and three entries, with eviction, explicit clearing, and no retention of oversized jobs. This bounds retained cache data, not active-job peak memory.
- Head-map reuse across placement candidates and indexed sampled-frame lookup. Existing placement safety/stability tests pass; no end-to-end speedup is claimed yet.
- Correct hero-token handling for words ending in `s`.
- Main CLI `--style baseline|v1|v2|v3` and `--phrase-aware-chunking`, plus matching Colab controls. Existing baseline defaults remain selected.
- Dynamic SRT exports reuse final caption groups; V1 pipeline resolution no longer mutates the caller's style.
- Same-filesystem staged video output: a failed compositor cannot overwrite an existing successful video.
- Updated README invocation, configuration guidance, and test command.

Validation after this pass: **260 tests passed** with `python -m unittest discover -s tests -q`; `git diff --check` passed. New regressions cover encoded output timing, configuration through the pipeline, alignment provenance, cache limits, metadata, CLI integration, SRT boundaries, and preservation of output after an encoder failure. The broader audit backlog is not all complete.

Still open: independent pause/VAD integration; actual-model/device and complete timing/fallback diagnostics; benchmark video/metadata pair consistency; `--no-highlight` semantics in baseline dynamic mode; phrase-chunker scoring/diagnostic issues; video traversal/batched inference and GPU lifetime profiling; streaming intermediate media; broader media/overflow coverage; dependency/configuration consolidation; full benchmark regeneration and review; Colab and clean-machine packaging validation. No fresh model-driven benchmark renders, CUDA profiling, or Colab execution were performed in this fix pass.

---

Reviewed the current working tree, including the existing uncommitted speech-timing changes. This is an assessment of the implemented CLI/Colab subtitle project, not a proposal to add a web application or rewrite its architecture. No application source or existing tests were changed for this audit.

## Current state

The main pipeline is implemented: local transcription, transcript correction, caption chunking, semantic emphasis, three newer style variants, sampled visual analysis, stable placement, optional foreground compositing, MP4 rendering, SRT export, and benchmark tooling. The separation between placement and occlusion is useful and should remain.

The largest remaining gaps are integration correctness, encoded timing verification, consistent configuration, trustworthy diagnostics, and finishing the reviewer-facing workflow. Performance work should start with vision and intermediate media generation.

### Verification performed

- Ran `.venv\Scripts\python.exe -m unittest discover -s tests -q`: **249 tests, 247 passed, 2 failed**, 8.896 seconds reported by unittest.
- Ran `.venv\Scripts\python.exe -m pip check`: no broken installed requirements.
- Ran the main CLI help command and inspected the Colab notebook.
- Ran a real FFmpeg PNG-concat overlay reproduction: a requested 0.051-second onset became a 0.040-second encoded overlay timestamp; its requested 0.151-second end became 0.160 seconds.
- Reproduced V3 disabled/zero configuration values being replaced by defaults during subsequent pipeline-style resolution.
- Reproduced transcript alignment losing confidence and source/aligned timing metadata even when transcript text matches exactly.
- Verified both V2 image snapshots still match; removing the newly added metadata fields also restores the original pre-change serialized-state hashes.
- Inspected saved benchmark metadata and reports. Their timings are historical local measurements, not fresh end-to-end measurements of every current change.

Not verified here: fresh full Whisper/YOLO renders on both benchmark clips, CUDA memory behavior, Colab execution, PyInstaller distribution, other operating systems/Python versions, or subjective visual equivalence against Veed. Installed dependency consistency is not a security audit.

## Fix first

Effort estimates assume one engineer familiar with the project. Small means roughly half a day or less; medium means roughly one to two days. These are planning estimates, not commitments.

| Priority | Finding | Evidence and consequence | Recommended action | Effort |
| --- | --- | --- | --- | --- |
| P1 | Encoded overlay timing loses millisecond precision | `compositor.py:107` uses PNG concat without setting an explicit image time base. Real FFmpeg reproduction maps 51 ms to 40 ms and 151 ms to 160 ms. Layout-only onset assertions cannot detect this. | Preserve timing through the overlay encode; define onset rounding against source frame timestamps. Add a tiny encode-and-decode test with short words, silence gaps, and 24/30/60 FPS sources. | Medium |
| P1 | Long-pause protection regressed | `caption_chunker.py:271` permits a merge across a pause when either caption has one word. Existing test `test_micro_caption_does_not_cross_large_pause` fails: `Brief` ending at 0.30 and `later` starting at 0.90 merge into one caption. Changes are shared by baseline/V1/V2 as well as V3. | Restore a hard pause boundary, or introduce an explicit, tested style-specific policy if crossing silence is intentional. Do not change the expected test result without deciding the behavior. | Small |
| P1 | Explicit V3 configuration does not survive pipeline resolution | `styles.py:144` onward uses `or` to distinguish unset values from false/zero. A style resolved with glow, speech anchoring, and entrance disabled becomes enabled again; offsets 0 become 30/130 ms. | Represent unset values separately from explicit values; make resolution idempotent. Test through `run_pipeline`, including explicitly disabled and zero settings. | Small–medium |
| P1 | Transcript correction destroys timing provenance | `transcript_align.py:49`, `:81`, and `:122` reconstruct `Word` using only text/start/end. A word with confidence 0.42 and aligned start 0.12 returns confidence 1.0 and null ASR/aligned fields. Unequal replacement blocks also distribute time uniformly. | Preserve metadata with field-preserving replacements for matching/one-to-one tokens. Clearly mark interpolated tokens and retain their source interval; do not report interpolated times as measured acoustic alignment. | Medium |
| P2 | Regression gate has an outdated state snapshot | `tests/test_typography.py:125` fails on serialized state hashes. The image hashes match at both tested sizes; removing added metadata restores the original hashes exactly. | Separate visual compatibility assertions from the serialization schema contract, or version the schema and update its snapshots with evidence. There is no demonstrated V2 pixel regression in this fixture. | Small |

## Work remaining to finish the current feature set

### 1. Connect the newer features to the actual entry points

`cli.py` exposes the original display modes and dynamic/placement/occlusion flags, but no V1/V2/V3 selection, font-pair selection, phrase-aware chunker selection, or Whisper model/device controls. `scripts/generate_baselines.py` exposes style versions, but not `phrase_aware_chunking`. The Colab notebook calls the original CLI, so reviewers following the advertised path cannot select the newer typography/reveal implementations.

Add one mutually exclusive style selector, a deliberate chunker option, and only the useful processing controls. Resolve configuration through the same path used by benchmark runs. Update the notebook and README around the chosen supported experience. This does not imply silently changing the current default design. **Priority P1 for a reviewer-facing release; effort medium.**

### 2. Finish independent pause analysis and timing diagnostics

`pause_analyzer.py:29` has no production caller or direct test caller. `SpeechPause` never reaches caption planning, layout, or pipeline diagnostics. The extracted audio temporary directory closes before caption planning, so integration must happen while audio is available, or explicitly retain decoded audio for that stage.

Currently, `transcriber.py` initializes `aligned_*` equal to ASR timestamps. There is no independent forced-alignment stage. The new timing system is primarily scheduling from ASR timestamps, with an offset; it should be described accordingly.

Additional consistency problems:

- `Word.visual_reveal_time()` prefers `asr_start`; speech-anchored interval calculation prefers `aligned_start`. They diverge if alignment ever changes.
- `RenderedWord.asr_start/asr_end` are declared but not populated by `_v3_word_states`.
- `desired_visual_start` is calculated from the effective offset after clamping, so it can equal the actual start instead of showing the original request.
- `_normalise_timeline` reconstructs states without preserving entrance flags/progress. The renderer currently uses per-word transforms, so this is metadata loss rather than a proven missing entrance effect.
- `PipelineDiagnostics` does not carry the engine's per-word timing diagnostics or pause-analysis status.

Use one authoritative timing record through planning, rendering, and reporting. Add focused coverage for both VAD success and fallback. **Priority P2; effort medium.**

### 3. Make diagnostics describe the real rendered configuration

There are confirmed mismatches in benchmark and diagnostic code:

- `benchmark_utils.py:154` records V3 `hero_word` using the V2 `confident_emphasis_index`, while rendering uses `v3_hero_index`. For `as a family`, V2 has no hero but V3 selects `family`; the metadata reports no hero. For `beautiful mountains ahead`, the selected indices also differ.
- `benchmark_utils.py:171` compares a landscape candidate name with the label `scene-aware`. Therefore every landscape caption is counted as moved from baseline. The saved Tom report says 33 moved captions but only 2 actual placement transitions.
- Metadata records the requested Whisper model, not the actual fallback model/device/compute type. It omits input hashes, code revision, dependency versions, and relevant chunker/timing results needed to identify comparable runs.
- `diagnose_timing.py` rebuilds V3 with fresh defaults and `portrait=False`, omitting production fitting/merging/placement configuration. Its results are a simulation using saved words, not an audit of the saved MP4.
- The `Calculating layout` progress phase contains the entire vision phase. Their recorded durations overlap and must not be added together.

Record the actual resolved run, its fallback events, final plans/states, and non-overlapping phase timings. Reuse those records in diagnostic tools instead of maintaining another pipeline. **Priority P2; effort medium.**

### 4. Finish benchmark acceptance

The manifest currently contains two clips: talking head and busy machinery. Outputs exist locally, including Veed exports, but the generated comparison scorecards and priority-fix sections are still blank. The saved Bucket V3 metadata lacks the newer glow and speech-anchoring configuration fields, so it does not establish acceptance of the same current V3 behavior as Tom.

After correctness fixes, regenerate both with one identified configuration and finish review notes. Then add a small representative set covering fast speech, long pauses, moving/multiple subjects, scene cuts, rotation/VFR, and difficult audio. Keep this a focused acceptance set rather than accumulating more hand-tuned examples. Include a portable result summary; generated media/metadata are largely ignored by Git and tracked review documents contain local absolute paths. **Priority P2; effort medium plus review time.**

### 5. Align export and option behavior

- `_export_srt` in `pipeline.py:618` independently groups every eight words. SRT boundaries therefore do not match the semantic captions shown in the MP4. Reuse final caption plans for dynamic modes while preserving legacy behavior where required.
- `--no-highlight` and CLI text-color overrides act on `StyleConfig`, but the original dynamic renderer reads its colors from `CaptionStyle`. Clarify or implement their behavior in dynamic mode; currently a user can disable highlighting through the CLI and still get tone-based active coloring.
- The pipeline always extracts audio; an input with no audio fails before reaching the compositor's no-subtitles path. Decide whether to return a clear unsupported-input message or produce a pass-through result.

**Priority P2; effort small–medium.**

### 6. Improve failure and artifact handling

The ordinary compositor writes directly to the output with FFmpeg `-y`; an interrupted or failed run can replace an existing successful output with a partial file. The benchmark generator already has staging helpers that can inform a shared implementation.

The benchmark generator promotes media at `generate_baselines.py:171` before writing metadata. A metadata failure leaves a new video with old metadata despite the exception message claiming successful outputs were preserved. Use a run directory/manifest or another clear strategy for keeping video and metadata consistent.

Vision, occlusion planning, and foreground rendering catch every `Exception` and print a fallback. Keep graceful degradation, but distinguish expected capability failures from implementation failures and record degraded status in structured diagnostics. A strict benchmark mode should surface regressions instead of accepting a downgraded output.

**Priority P2; effort medium.**

## Optimization priorities

### Evidence from saved runs

These are existing local metadata values, inspected during this audit. They are not new performance measurements.

| V3 clip | Video length | Total processing | Transcription | Vision | Subtitle PNG rendering | Overlay encoding | Final compositing |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tom | 39.77 s | 90.80 s | 16.15 s | 50.66 s | 4.94 s | 6.15 s | 12.62 s |
| Bucket | 26.83 s | 36.41 s | 12.72 s | 17.39 s | 1.39 s | 0.95 s | 3.69 s |

Vision is approximately 56% of the saved Tom run and 48% of Bucket. This supports optimizing visual analysis before semantic scoring micro-optimizations. It does not establish how much faster any proposed change will be.

| Order | Opportunity | Code evidence | Targeted change and acceptance condition |
| --- | --- | --- | --- |
| 1 | Repeated video seeks and one-frame model calls | `vision.py:83` seeks to every sampled frame and invokes `model.predict` individually. | Benchmark sequential decode/grab and bounded inference batches against current seeking. Select by actual total time and memory; preserve sampling timestamps and placement quality. Do not lower analysis FPS without evaluating missed obstructions/cuts. |
| 2 | Unbounded retained vision results | Class-level `VisionAnalyzer._cache` has no eviction or clear lifecycle. Four 160×90 uint8 maps at 7.5 samples/s retain roughly 25 MiB per minute of 16:9 video, before object overhead. | Add a byte/entry limit or run-scoped cache; expose clear/reuse behavior. If caching across processes, key by source and analysis/model version. |
| 3 | Whisper cache survives the supposed GPU handoff | `_load_model` keeps up to four live models. `_release_gpu_cache` calls PyTorch cleanup, but cached CTranslate2 models remain referenced. | Explicitly manage Whisper lifetime/unloading before YOLO where memory is constrained. Measure actual CUDA peak memory; keep reuse for iterative jobs when memory allows. No OOM was reproduced in this audit. |
| 4 | Full-frame temporary media and repeated encoding | `compositor.py` writes every subtitle PNG, then an overlay MKV. Foreground mode also writes a PNG for every mask frame across the full video, including inactive intervals. | After timing is correct, evaluate streaming masks/overlays to FFmpeg, cropping subtitle assets, and caching repeated visual states. Measure wall time and temporary bytes on long/high-resolution clips. Preserve the existing output as a visual reference. |
| 5 | Repeated placement preprocessing | `_candidate_metrics` recomputes connected-component head maps for each of eight candidates and up to three samples per caption; `_sample_caption_frames` scans all analyses three times per caption. | Precompute head maps once per sampled frame; use indexed timestamp lookup. Consider integral region sums only if profiling still identifies occupancy scoring as material. |
| 6 | Repeated semantic/geometry work | Line-fitting repeatedly calls `analyze_captions([caption])`; geometry is recomputed during fitting, measuring and positioning. Keyword ranking is also performed twice inside `analyze_captions`. | Reuse ranked keywords and per-run measurements keyed by complete semantic/style inputs. V3 local fitting and final transcript-wide hero scoring can disagree, so make the context consistent before caching it. |
| 7 | Repeated transcription during style iteration | Vision can reuse in-process results; transcription caches the model but not the word result. Audio is encoded to MP3 and decoded again. | Add opt-in transcript-result reuse keyed by audio/language/model/prompt/settings. Evaluate mono PCM or a decoded waveform to remove lossy intermediate audio and duplicate decoding. |

The DP chunker is bounded by `hard_max_words`; it does not enumerate all possible word pairs for normal defaults despite its O(n²) introductory description. It should not be treated as the principal runtime bottleneck without measurements.

## Redundant or misleading code to clean up

| Item | Why it is redundant or misleading | Action |
| --- | --- | --- |
| Style flags on both `PipelineConfig` and `StyleConfig` | Six booleans encode one style selection, with precedence rules duplicated across pipeline and scripts. V1 also mutates the caller's style object. | Introduce one authoritative internal style selection and compatibility adapters; preserve existing external flags until intentionally deprecated. |
| Unused private helpers | Repository reference scan finds no callers of `LayoutEngine._display_text` or `_combined_person_mask`. | Remove after confirming no documented external dependency. |
| Unconnected pause module | `analyze_speech_pauses` exists but is neither integrated nor directly tested. | Complete its intended integration or explicitly defer it; do not assume its presence means pause-aware processing is implemented. |
| Duplicate/inert style settings | `normal_reveal_duration`/`highlight_reveal_duration` coexist with the used millisecond fields; `white_glow_expand_ratio` is copied but not consumed. `StyleV3Definition.segmentation=False` does not stop the YOLO segmentation used for placement. | Remove stale fields or wire them up; name analysis and foreground compositing separately. |
| Unused placement compatibility arguments | `allow_occlusion`, `occlusion_min_overlap`, `occlusion_max_overlap` are accepted but ignored intentionally. | Document/deprecate compatibility inputs; avoid presenting them as functional controls. |
| Multiple configuration builders | CLI and benchmark scripts construct defaults independently, while diagnostic scripts implement another partial pipeline. | Share one small configuration/planning utility where behavior should match. Avoid a broad framework rewrite. |
| Duplicate dependency declarations | `requirements.txt` repeats `pyproject.toml`; `requirements-colab.txt` only includes it. | Use one source of dependency declarations and record a tested constraints/lock environment for reproducibility. Current declarations are unbounded; no claim about specific vulnerable/outdated versions is made. |
| Repeated version-to-path conditionals | Baseline generation/evaluation repeat nested V1/V2/V3 ternaries for folders, labels and suffixes. | Replace these with one explicit metadata mapping when adding the shared style selector. |
| Serialization snapshots coupled to unrelated metadata | Whole `asdict` hashes fail when harmless fields are added. | Test visual states and the versioned serialization schema separately. Keep frozen pixel fixtures. |

Baseline/V1/V2 rendering and the two chunkers are not automatically redundant: they provide supported behavior, comparison baselines, and compatibility. Keep them until the supported style/chunker set is explicitly decided. Likewise, the font registry and shared V3 measurement/drawing code already solve useful problems and should stay.

## Additional correctness and maintenance backlog

- **Opt-in DP optimization is not strictly globally optimal for its stated scoring.** At `caption_chunker_v2.py:496`, the transition score depends on previous chunk length, but the DP retains only one state per endpoint. A lower-scoring prefix with a different last-chunk length can become better at the next transition. Track previous length as part of the state or remove that dependency. This is a static algorithm finding, not a measured quality loss on the benchmark clips.
- Several DP tuning arguments, including `preferred_max_words` and `preferred_max_duration`, are passed into scoring but do not control the hardcoded scoring rules. Diagnostic rows are collected before micro-merging and returned unchanged after merging, so rows can cease to correspond to returned captions. Fix these before exposing the controls widely.
- `select_v3_hero_index` uses `rstrip("'s")`, which removes any trailing sequence of apostrophes and `s`, not a possessive suffix. For example, `mass` becomes `ma`. Use explicit suffix handling; preserve meaningful words ending in `s`.
- Standalone long words/fixed-count lines can exceed available width; the fit helper stops splitting at one word and placement clamps the rectangle, not the actual glyphs. Define a deliberate overflow rule and validate actual rendered bounds for extreme inputs.
- `get_video_info` parses human-readable FFmpeg output. Add coverage for multiple video streams, attached artwork, non-square pixels, and variable frame rate before extending supported media guarantees. This is an input-coverage risk, not a reproduced failure on the current clips.
- CI already runs unittest on Windows/Linux/macOS and Python 3.9/3.12. Keep that useful gate; add small real-media smoke tests and a wheel install smoke test. The current tests largely mock encoding/model execution, which is why valid Python states can coexist with incorrect encoded timestamps.
- The PyInstaller spec needs an actual clean-machine build/run validation before standalone executable support is claimed. No frozen executable was built during this audit.
- README says 128 passing tests; the current tree has 249 with two failures. Style review documents also reflect older settings (for example earlier Allura scaling). Label historical reviews clearly and update current instructions after verification.

## Suggested execution order

1. **Restore correctness:** pause-boundary regression, V3 override preservation, transcript metadata retention, and the state-schema test. Keep each change narrow.
2. **Verify the actual video timeline:** fix overlay time-base handling and add encoded-output acceptance tests before further millisecond-level animation tuning.
3. **Complete integration and reporting:** shared style/chunker configuration, CLI/Colab access, actual-run diagnostics, corrected benchmark metrics, matching SRT output, reliable artifact promotion.
4. **Measure and optimize:** establish one identified baseline; optimize vision traversal/cache/model lifetime, then intermediate rendering I/O. Compare timing, peak memory, temporary storage, and visual safety against that baseline.
5. **Finish acceptance:** regenerate both current clips with matching settings, fill review notes, add the small edge-case set, update docs, and verify packaging. Remove only confirmed dead/stale code after compatibility gates pass.
