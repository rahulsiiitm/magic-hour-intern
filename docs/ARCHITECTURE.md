# Caption engine architecture

`magic_hour_subtitles/pipeline.py:run_pipeline` is the production orchestrator. `magic_hour_subtitles/cli.py`,
and `magic_hour_subtitles/__main__.py` construct configuration and call it.
The numbered layers define ownership; understanding and speech work may be
interleaved as dependencies require.

```mermaid
flowchart TD
    Video --> Media[Layer 0: _0_media]
    Media --> Understanding[Layer 1: _1_understanding]
    Media --> Speech[Layer 2: _2_speech]
    Understanding --> Creative[Layer 3: _3_creative]
    Speech --> Creative
    Creative --> Normal[Normal contract]
    Creative --> Manual[Selected manual template]
    Normal --> Plan[CreativePlan]
    Manual --> Plan
    Plan --> Layout[Layer 4: _4_layout]
    Layout --> Approved[Approved execution states]
    Approved --> Render[Layer 5: _5_render]
    Render --> Output
```

`run_pipeline` only orchestrates. A canonical CreativePlan file goes straight
to replay; any other run passes one private `_PipelineRun` state through named
stage functions in `magic_hour_subtitles/pipeline.py`, in this order:

| Stage | Functions | Layer it calls into |
|---|---|---|
| Config resolution | `_resolve_run_config` | renderer style, route guards, explicit template |
| Media and speech | `_prepare_media_and_speech` | `_0_media` metadata/audio, `_2_speech` canonical speech plan |
| Understanding | `_understand_content`, `_resolve_caption_policy` | `_1_understanding` classification/profile; behavior, placement and template defaults |
| Creative style | `_resolve_visual_style` | `_3_creative` normal-mode guard, presets, typography, visual style plan |
| Layout and approval | `_plan_and_approve_layout` | segmentation, prominence, creative direction, placement (with recovery), CreativePlan compile/projection, `_4_layout` states, contrast, contextual palette, cut/readability safety, occlusion |
| Sealing and compose | `_seal_creative_plan`, `_compose_output` | `_3_creative` plan sealing/save, `_5_render` through the sealed plan |
| Artifacts | `_resolve_animation_policy`, `_print_resolution_summary`, `_write_artifacts` | resolution traces, SRT, occupancy and `PipelineDiagnostics` |

Visual analysis runs at most once, on demand (`_ensure_analysis_bundle`). The
stages share one ordered `creative_diagnostics` dict because it is sealed into
the CreativePlan provenance. Callers and tests still patch the layer functions
through their `magic_hour_subtitles.pipeline` imports.

Auto Designer is future work. It has no implementation or selection route.
Magic Hour HQ integration contracts and open questions are in
[INTEGRATION.md](INTEGRATION.md).

## Ownership and actual runtime path

| Boundary | Modules and responsibility |
|---|---|
| Media | `_0_media/ffmpeg.py`: probing, extraction, encoding helpers; `identity.py`: source fingerprints |
| Understanding | `analysis_bundle.py`, `analysis_cache.py`, `vision.py`, `occupancy/`: shared evidence, subjects, faces, source text and forbidden regions; `subject_saliency.py`: BiRefNet subject masks for focus placement |
| Speech | `transcription.py`, `alignment.py`, `transcript_normalizer.py`, `canonical_speech.py`, chunkers and prominence/prosody: timed words and segmentation; `prosody.py` also owns audio decoding (`decode_audio_mono`, `audio_time_offset`) and `music_beats` (bass hits of a steady music bed, for templates that rank giant words by `beat_score`); `speaker_voices.py`: local voice-cluster `speaker_id` labels (templates with `character_colors`); `speech_cache.py`: the stored final speech plan a restyle of the same video reuses. The pipeline run decodes the soundtrack once (`_PipelineRun.mono_audio`) and computes music beats at most once (`music_beat_times`) for any consumer |
| Creative | `planning/caption_analysis.py`, `style/template_registry.py`, `style/template_adaptation.py`, `placement/`, `palette/` (incl. `scene_accent.py` per-shot accents and `character_colors.py` on-screen characters with one color each, CLIP from the local cache), `motion/`: semantic/design decisions and policy safety |
| Plan | `creative_plan.py`, `planning/creative_plan_compiler.py`, `creative_plan_io.py`: canonical decision contract, projection, sealing, save/load |
| Layout | `layout.py` (`LayoutEngine` construction, public API, fitting, execution approval and the measured bottom safe-margin pass `enforce_bottom_safe_margin`) composes `caption_states.py` (`CaptionStateBuilder`: timed state, reveal-interval and pagination building) and `caption_geometry.py` (`CaptionGeometry`: measurement, line composition, positioning, containment, `resolve_word_scale`); `geometry.py` (spatial primitives, `is_portrait`), `text_measurement.py`, `keyframe_sampling.py`, `contrast_adapter.py`, `temporal.py` |
| Render | `renderer.py`, `compositor.py`, `export.py`: deterministic rasterization, compositing, encoding and validation; every final export is H.264 High yuv420p with `+faststart`, probed after encoding |
| Shared | `core/models.py`, `core/contracts.py`, `core/caption_rows.py`: shared data and row grammar |
| Orchestration | `pipeline.py` (stages) and `pipeline_support.py` (diagnostics printing, SRT export, coverage validation, GPU cleanup) |

Creative `style/` module map:

| Module | Owns |
|---|---|
| `template_registry.py` | Template identities, status lists and every per-template setting ([reusable settings](TEMPLATES.md#reusable-template-settings)) |
| `caption_style_presets.py` | Font, color, shadow/glow and readability-device primitives per preset |
| `template_adaptation.py` | Applying a template's settings to style, layout and caption plans |
| `*_treatments.py` | One text grammar each (Redline kinetic, Pastor stressed headline, Ezra isolated word, Glow script word, Sara balanced rows, lime background cards) |
| `readability.py`, `visual_style_plan.py` | Bounded readability support and the video-wide visual style plan |
| `platform_presets.py` | TikTok/Reels/Shorts platform defaults and safe areas |
| `renderer_style_defaults.py` | Default style definitions per renderer mode (dynamic, editorial, polished) and caption-behavior defaults |
| `content_style_policies.py` | Content categories, style families, placement policy types and podcast format rules |
| `approved_creative_styles.py` | Approved font pairings and effects for non-template (category-driven) creative styling |
| `style_behavior.py` | Runtime behavior of each caption style mode (`resolve_style_behavior`) |

The container end is the export duration contract, including a source whose AAC
priming/edit list advertises an end beyond decoded samples. Media probing uses
existing PyAV metadata for the precise duration when available, retaining
FFmpeg's displayed duration as a fallback. Compositing pads decoded audio with
silence to that end and caps output there; it preserves the picture frame clock
and caption onsets. Players retain the last picture during any short audio-only
tail. No speech is repeated or removed to repair the duration discrepancy.

Source-text occupancy shares the existing vision sampling pass. A bounded
960px luma map preserves lettering independently of the smaller subject/clutter
maps; the analysis manifest version invalidates caches that lack this evidence.
A cache hit replays the stored frame evidence at full float precision, so it is
bit-identical to a fresh analysis; only manifest identity fields are rounded to
keep cache keys stable. Changing the stored row encoding bumps the cache format
version, which changes the key and forces re-analysis.
YuNet's five landmarks use the sampled frame's coordinates. Head pose uses
frame-sized estimated camera intrinsics and an image-axis 3D reference;
non-finite, behind-camera or poorly reprojected fits fall back to the coarse
eye/nose ratio. This estimates screen-facing direction, not gaze or calibrated
pose accuracy. `vision-analyzer.v5` invalidates evidence from the earlier pose
algorithm without removing existing caches.
The default occupancy registry groups aligned glyphs with OpenCV and tracks
their time-bounded envelopes before placement. Layer 3 consumes these through
the existing face/text exclusions; Layer 4 retains measurement and fitting
ownership. Luma evidence is stripped from sealed compositor masks, so historical
CreativePlans retain their approved geometry and no inference runs on replay,
except the person matte of the behind-the-person templates, described under plan replay.

Speech alignment separates decoder word onsets from CTC letter-posterior peaks.
Connected speech uses decoder onsets; sustained 500–4000 Hz attacks after
pauses refine boundaries on a 5 ms clock, with a 250 ms search around the CTC
peak. This excludes bass music from the attack measurement. The attack is the
last rise before the CTC peak, so a previous word's echo inside the pause cannot
pull the onset early. CTC occurrence
evidence also checks short decoder words that absorbed a silent pause: a clear
sustained speech-band attack after a CTC-confirmed pause can delay their onset,
without moving connected speech or applying a global audio shift. A decoder
onset may not lead a confident CTC peak near its ASR span by more than 100 ms
(`MAX_ONSET_LEAD_SECONDS`, source `ctc-capped-whisper-onset`); Whisper otherwise
showed words up to ~0.5 s before they were spoken in connected speech and song.
Unpunctuated lyric transcripts, whose only structure is a capital at each line
start, get a full stop at every line end before sentence casing
(`transcript_normalizer.punctuate_lyric_lines`); punctuated speech is unchanged. CTC occurrence
drift beyond 200 ms is re-anchored locally. Speech timing disables destructive
VAD cropping and temperature fallback. The primary model is large-v3-turbo
(faster-whisper, CUDA float16); poorly supported English spans route to
deterministic 30-second windows of the same cached model on CPU/int8, with no
download.

These decoder settings differ from Magic Hour's production subtitle worker,
which uses the same model with VAD on and library defaults. Compared on the
music-heavy clips `spider_man_vs_smart_hulk`, `real_steel` and
`infinity_war_park_fight` (2026-11-01), the worker settings kept fewer words
(134/51/126 versus 147/73/153), dropping lines under music such as "Save your
breath", "Get him!" and "I'm being beamed up". The current settings are kept,
except language: like the worker, the default `language="auto"` detects it
with Whisper on the first 30 seconds of VAD-kept speech (the unfiltered
opening when VAD keeps nothing), so an instrumental intro cannot decide it.
The detected code is the plan's `language` and drives the English prompt,
CTC alignment, recovery and sentence casing, which stay English-only. An
explicit `--language` code skips detection. Supplied timed words have no
detection and default to English. A video with no audio stream transcribes
generated silence of its length, so it exports with no captions like a
silent soundtrack.
Transcribing a Demucs vocal stem instead of the mix recovered extra dialogue
on `infinity_war_park_fight` but invented lyrics from the `real_steel` crowd
chant, so separation is not used. Recovery
replaces a primary phrase only when recovery words overlap its time interval;
primary phrases in gaps remain, including when recovery returns no words.
Recovery decodes only its fixed 30-second windows, so a primary phrase that
crosses a window edge keeps its words outside every window (Spider-Man vs Hulk:
"Both fighting a losing battle against the" before the 30 s block).
A complementary VAD pass can refine an omitted utterance when the unfiltered
primary decode agrees on at least three words and half its tokens at the same
time. VAD-only utterances are not added. Competing decodes at the same occurrence
retain recovery authority. Recovered words that are the primary's word at the same occurrence (350 ms)
keep the primary's punctuation and case. English transcription without a caller
prompt uses a style-only punctuated prompt (`transcription.DEFAULT_ENGLISH_PROMPT`):
with previous-text conditioning disabled, large-v3-turbo otherwise writes
unpunctuated lower case, and caption chunking needs sentence punctuation. A
caller prompt replaces it; the provenance fingerprint records the prompt used.
With the prompt, Whisper can start its first segment after a short opening
line by another voice (Tom Holland clip: "Close to them." at 0.0-0.5 s, first
segment at 0.6 s). When at least 0.3 s precedes the first word and voice
activity detection hears at least 0.15 s of speech there, that stretch is
decoded again on its own with the same settings (`transcription._recover_opening`).
Short music openings make Whisper invent text or echo its prompt ("No. Well,
okay."), so only segments with average log probability of at least -0.6 that
are not a piece of the prompt are kept. On the 26 evaluation clips this adds
"Close to them." to the Tom Holland clip and nothing anywhere else; the
words after the first decoded word never change. Every run also records
`speech_without_words`: stretches of at least 1 s where voice activity
detection hears speech that no final word covers, as a review report of
possibly missed lines (music can register as speech, so nothing is deleted
or recovered from it). A recovery run of four or more identical consecutive
tokens ("no, no, no, no" over music) is rejected only when the primary decode
does not also repeat that token at least four times at the same occurrence
(350 ms timing tolerance). Agreed repetitions stay. Rejected runs are recorded
in rejected words; only individual primary/VAD words intersecting their time
intervals are suppressed, preserving the rest of each phrase.
Stretched
decoder words receive a contextual timing check; matching crops may refine
timestamps but cannot introduce transcript tokens. The original audio remains
the alignment and export source. Segment gating
requires both no_speech_prob >= 0.6 and avg_logprob <= -1.0. Unsupported words
require weak decoder and CTC evidence plus weak utterance context before deletion;
CTC below 0.1 always disqualifies a Redline accent, including semantic fallback.
Canonical provenance records primary/effective runtime, recovery windows, segment
decisions, rejected words and speech without words. The sealed CreativePlan retains this audit.
Speaker labels also constrain segmentation: unknown words do not erase the
preceding known speaker, and a subsequent different known speaker starts a
new utterance. `chunking_rules.has_speaker_change` keeps micro-caption merges,
flash guards and phrase repairs from mixing known speakers; word text and
clocks remain unchanged. This applies to supplied labels and local voice labels.
Redline and Sara seal frame-exact ordinary compositing
into the plan so fractional-rate exports and replay share one caption clock.

For Redline, `prominence.py` measures word RMS, a 40 ms/10 ms pitch contour,
and duration per estimated syllable on the same normalized media clock. It ranks
within sentence/breath groups from `caption_chunker.py`, across visual blocks;
RMS and pitch contours are detrended before scoring (35% duration, 35% pitch,
30% RMS). The last content word gets a 0.02 nuclear-accent lead; function, degree and honorific
words require a 0.10 lead over content words. Unavailable audio uses a recorded
semantic fallback. Templates with `acoustic_phrase_stress` take each phrase winner
(`semantics/acoustic_phrase_stress.py`); Redline's visual owner, `redline_treatments.py`, then applies
the shared content-keyword cadence: supported content and role/passion subjects
take priority over generic stress, and quiet display blocks receive a meaningful
accent at least every two blocks when supported words are available. Standalone
contrast beats remain. Added or replaced semantic accents use normal accent
strength, never the previous word's acoustic hero score. The speech scorer and
other templates retain their existing acoustic policy.

Manual CREATIVE prepares media, builds the analysis bundle and canonical speech
plan, analyzes captions, resolves the explicit template, adapts its grammar with
measured context, and calls `compile_creative_plan`. Decisions are projected through
`creative_plan_to_layout_input`. Layout builds states; contrast/readability, subject
regions, cut-tail trimming and containment approval complete before
`finalize_creative_plan` seals execution. `compose_creative_plan` executes those
approved states through the normal compositor.

Templates with keyframe motion (currently
`ezra` and `pastor`, see [TEMPLATES.md](TEMPLATES.md)) re-sample the layout
states with `_4_layout/keyframe_sampling.py` before contrast/readability approval,
so approval and the sealed plan see the animated states. The overlay frame clock
has one owner, `_5_render/compositor.py:overlay_frame_clock`; exact rational frame
rates come from `_0_media/ffmpeg.py:exact_frame_rate`.

NORMAL follows the same media/speech/analysis foundation. It suppresses creative
style/category overrides, uses `normal-subtitle`, produces the current plan/layout
execution contract, and uses the existing renderer. Its forbidden-occupancy safety
escape is described in [PLACEMENT.md](PLACEMENT.md).

## Plan authority and replay

`creative_plan.v1` is a persisted schema identifier, not a product generation.
Approved artifacts retain typography, motion, layout, intervals, safety records
and applicable compositing evidence. Bundled registered fonts are fingerprinted
and validated. Source identity and artifact checksum are checked.

At pipeline entry, canonical saved plans are detected before ASR, alignment,
vision or inference. `creative_plan_replay.py:render_from_creative_plan` validates
the artifact, restores states and calls the same compositor. It does not select
a new template or restyle captions. Missing fonts, changed source content,
tampering and unsupported execution primitives fail clearly.

**Exception: behind-the-person templates.** `billboard`, `skyline`, `horizon` and `eclipse` seal
`dense_person_matte` and `person_matte_backend` into the compositor settings
instead of the matte itself, so replay constructs `DensePersonMatte` and re-runs
YOLO (and SAM 2 with BiRefNet for `sam2`) on the source, unless the restyle
cache (`person_matte_provider`, see [integration](INTEGRATION.md)) already
holds this exact matte. A replayed lime render without it costs inference time
and GPU memory, and may differ slightly if the model weights or device change. Replay checks the local weights first and
raises `MissingCreativePlanAssetError` naming the missing files instead of
letting Ultralytics download them. Mattes are not persisted while lime is a
CLI-only experiment; persisting them (an inference-free replay) is part of
promoting lime.
Unsealed older canonical plans retain reconstruction compatibility. Older contextual
files retain a loading adapter and may require ordinary speech preparation; they
are not sealed execution artifacts.

Legacy progressive-reveal exports composite on a filled 30+ FPS clock and convert
to fractional source rates at encode. New progressive exports seal the compositor flag
`frame_exact_output` composites directly on the exact rational source rate
instead (normal compositing only; behind-subject and headline occlusion are
rejected). Templates can also opt in through `CaptionTemplateSpec.frame_exact_export`.
New progressive exports additionally seal `causal_word_reveal`: sparse state
boundaries round forward to the first output frame at or after onset, including
the difference-blended glyph stream. A word cannot bypass its canonical onset
through an earlier alignment timestamp. Both flags are sealed in compositor
settings; older saved plans retain their original clocks on replay.

The export contract is constant-rate, including for VFR inputs. The source `fps`
filter consumes decoded presentation timestamps before overlay, filling dropped
frame gaps without changing the audio clock. Probed average FPS is not a frame
timestamp. Fixtures must verify actual decoded PTS gaps, picture identity,
caption onset/removal and audio duration: sub-frame jitter can quantize away.
Unusual non-NTSC rates still retain the reported decimal precision; the snap
helper cannot recover an arbitrary rational from rounded metadata. Original VFR
frame counts are not preserved by this intentionally filled CFR export.

## Existing optional contextual planning

CREATIVE without a manual template may use `planning/creative_planning/` for
bounded local or cloud model treatments and `palette/subject_palette.py` for measured
accent selection. They feed the existing plan/layout/render foundation and cannot
replace manual-template or NORMAL styling. Unavailable/invalid responses retain
deterministic treatments. Review permits a bounded repair pass.

**Manual templates intentionally bypass the contextual planner, including Gemini
keyword/emphasis selection.** This preserves each template's authored emphasis,
typography, palette, placement and motion rules. Setting `--ai-creative`, choosing
a Gemini model or configuring its API key does not override that boundary.
Suppressed contextual planning and zero Gemini requests are expected for these
template runs; they do not indicate a provider failure or missing integration.

Template emphasis still runs: Redline combines measured acoustic stress with
deterministic content-word selection; Sara and Glow Script use the shared
deterministic phrase-keyword selector. Sharing keyword utilities with the
contextual planner does not invoke an LLM. Speech transcription, alignment and
scene/face analysis can still use their own models.

Sara additionally labels voices before segmentation and resolves character/shot
accent colors after emphasis styling, before placement and plan sealing. These
local passes are enabled by the template, independently of contextual AI flags.
Only authored accent colors change. The sealed word styles and safety diagnostics
preserve the decisions for replay; missing optional model support exposes a
warning and the recorded fallback. [Sara's contract](TEMPLATES.md#sara-tscaps-reference-recreation)
owns the priority rules, model requirements and acceptance limits.

The contextual request includes deterministic content-word candidates plus
neighbouring captions. Valid contextual choices remain; filler-only spans are
trimmed or replaced by the shared lexical ranking, and filler-only captions
become plain support. Shared selection in `planning/caption_analysis.py` covers
each two-phrase window with content emphasis when possible, and emphasizes at
least half the phrases when meaningful content permits. Role/identity and passion statements take
priority over spacing limits; no closed job-title dictionary is needed. This
policy is shared by general phrase prominence, Sara, Glow Script and contextual
planning. An empty LLM emphasis or SUPPORT role cannot silently erase the cadence:
selected words receive an explicit visible accent treatment. Filler-only phrases
stay plain. These guards do not rewrite words or their timing.

The CLI enables contextual planning and vision by default when no manual template
is selected; Python configuration uses explicit defaults. For
deterministic CLI execution use
`--no-ai-creative --no-ai-vision`. Model defaults are `llama3.2` and `moondream`;
CLI overrides and `CREATIVE_LOCAL_MODEL` / `CREATIVE_LOCAL_VISION_MODEL` select
providers. Caches and `.creative/` artifacts are generated local data.

`CREATIVE_BACKEND=gemini` selects cloud planning with `GEMINI_API_KEY` (or
`GOOGLE_API_KEY`); explicit Gemini model names also select that provider.
Without a backend override, unavailable Ollama models may cascade to Gemini
when a key is configured. `CREATIVE_BACKEND=ollama` keeps inference local.
Text and vision route independently; a cascade changes only Ollama routes,
preserving explicit Transformers models. Generation, cache identity and events
use the resolved route. Events retain `requested_model` and put the successful
candidate in `model`, including Gemini retries and later cache hits. Gemini
cache entries store that provenance; older entries without it are invalidated
through the cache key. Gemini credentials travel in the `x-goog-api-key`
header, rather than request URLs.

Palette authority is explicit user accent, explicit template, measured subject
evidence, then deterministic fallback. Selection cannot change speech timing or
base placement. Provider requests share an overall deadline and a per-request
budget. Local Transformers generation receives the remaining budget as `max_time`;
late results from loading, preprocessing or generation are rejected before caching.
This is cooperative: model loading and an in-progress generation step are not
forcibly interrupted. Ollama and Gemini HTTP calls use the remaining request
budget; availability probes also respect the overall deadline.
Invalid review JSON/IDs report review failure, including failed batches; they
cannot become empty approvals. Review cache keys isolate older permissive results
without changing saved-plan versions. Model confidence does not establish
ownership of every matching-color pixel.

Engine diagnostics use package logging with no library console handler. The
frame-analysis, speech and person-matte caches share `MAGIC_HOUR_CACHE_DIR`
(see [integration](INTEGRATION.md)); the frame-analysis folder can also be set
through `VisionConfig.cache_dir`, the CLI or `MAGIC_HOUR_VISION_CACHE_DIR`.
Location is excluded from analysis identity.

Occupancy failures remain nonfatal and logged. The analysis builder additionally
reports per-detector errors, preserves healthy evidence, and records identities
only for successful detectors. Pipeline occupancy diagnostics distinguish
successful empty evidence from unavailable/degraded detection through `available`,
`degraded`, `error` and `detector_failures`; this does not change caption geometry
or historical plan replay.

## Protected migrations

There is one production orchestrator and renderer. Internal classic/editorial/
polished behavior remains for compatibility/regression coverage; consolidation
requires old unsealed replay and output-equivalence proof.
`StyleConfig.caption_style_mode` (`CaptionStyleMode` in `core/contracts.py`)
is the only selector of these runtime capabilities; product modes are
`SubtitleMode.NORMAL` and `SubtitleMode.CREATIVE`. Plans sealed before this
field stored it as `style_v1/style_v2/style_v3` booleans (plus a no-op
`CaptionStyle.style_v1`). `creative_plan_io._upgrade_legacy_style_fields`
maps them while decoding the execution payload; the raw payload and its
fingerprint are unchanged, so such plans replay byte-identically. Delete the
adapter once no retained sealed plan carries those fields (verify by loading
every retained plan without it).
The dynamic-style hero word is `CaptionPlan.dynamic_hero_index` (chosen by
`caption_analysis.select_dynamic_hero_index`). It needs no decode adapter:
sealed plans never encode a `CaptionPlan`, only its resolved lines, word
styles and render states. Contextual-planning diagnostics report each caption
as `creative` or `deterministic_fallback`; these are runtime report values,
not saved-plan fields.

The CLI offers the manual templates of
`MANUAL_TEMPLATE_IDS` ([TEMPLATES.md](TEMPLATES.md)) and Normal. Older preset
definitions (`clean-editorial`, `podcast-short-*`, the automatic font pairings
such as `social_playful`) are not selectable templates: they drive the
automatic creative route used when no template is chosen, and several manual
templates inherit their defaults. Removing them needs that route retired and
their inherited values materialized first.

Deferred migrations, each blocked on separately approved behavior evidence:

1. **Placement:** `legacy` stays the default; `spatiotemporal` is blocked by
   forbidden collisions on the ASUS clip.
2. **Preset data:** see above.
3. **Renderer branches:** internal classic/editorial/polished branches
   remain until unsealed-replay equivalence fixtures exist; sealed replay
   stays authoritative.
4. **Benchmark tooling:** some helpers still accept historical metadata names.

The retired short-form renderer and evaluation-only DesignSystem executor are
removed. Active podcast format/placement/stability policies remain in the common
pipeline. Placement collision metrics live in `scripts/benchmark/placement_metrics.py`; production does not depend on scripts.
