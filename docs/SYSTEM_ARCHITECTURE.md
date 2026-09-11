# System architecture and next-upgrade guide

## Purpose

This is the handoff document for the next upgrade. It records the implemented system, its boundaries, configuration precedence, verification baseline, and the smallest high-value work that remains. It describes code inspected on 11 September 2026; historical experiment documents are evidence, not the current runtime contract.

## Runtime flow

`run_pipeline()` in `magic_hour_subtitles/pipeline.py` is the end-to-end product orchestrator.

1. Read `VideoInfo`, extract audio, and transcribe with local `faster-whisper`.
2. Optionally align supplied transcript text; for V3 English, optionally refine words with Wav2Vec2 acoustic alignment. Normalize numeric and transcript tokens.
3. Resolve content category: manual category wins; otherwise optional transcript and visual predictions are fused.
4. For podcast/talking-head content, resolve delivery format after category resolution: at or below 60 seconds is `short-clip`; longer is `long-form`. Long-form side captions use speaker-adjacent geometry derived from person envelopes, while retaining the existing overlap checks, cut-lock, and bottom-safe fallback. Short clips retain previous geometry until their creative direction is specified. Resolve style behavior, visual defaults, category policies, and explicit V3 preset. Build captions with the greedy or V3 phrase-aware chunker, then analyze tone and semantic roles.
5. When V3 creative style is active, profile captions and sampled visual intent; `CreativeDirector` assigns approved font/effect/motion/composition treatments. Prosody may change bounded visual motion only.
6. Build geometry and caption states. When smart placement or foreground compositing is requested, sample frames with YOLO segmentation and calculate clutter, motion, and scene-cut evidence.
7. Select the general production placement or podcast/interview planner. Enforce bottom-safe geometry. At cuts, trim silent post-speech tail rather than move active captions.
8. Optionally decide foreground-over-text compositing at the chosen placement. Render PNG states with Pillow and assemble source-audio MP4 with FFmpeg. Optional SRT is written beside it.

## Decision precedence

```text
manual style / caption preset / category / explicit layout or placement
                            ↓
                     automatic classification
                            ↓
                  category behavior and font policy
                            ↓
             safe production placement and rendering
```

Automatic analysis can choose among approved policies; it must not silently override an explicit user choice.

## Product boundaries

| Boundary | Owner | Contract |
| --- | --- | --- |
| Timed words | Transcription/alignment modules | Ordered `Word` values with source timing; display cleanup does not rewrite timing. |
| Caption plans | Chunkers and caption analysis | Readable phrases plus tone, keyword, and role annotations. |
| Visual policy | Profile, style, and content modules | Select approved policies only; do not render pixels or choose unsafe anchors. |
| Caption geometry | Layout and placement modules | A visible caption block has one base anchor for its segment. |
| Foreground interaction | Occlusion and compositor | Evaluate after placement; never turn overlap into a placement objective. |
| Output encoding | Compositor and FFmpeg helpers | Produce MP4 with source audio; renderer does not classify content. |
| Evidence | Tests and scripts | Benchmark product behavior; do not define it. |

## Production invariants

1. Production placement excludes top/upper anchors; manual top/upper requests resolve to `bottom-center-safe`.
2. Captions do not jump within a visible segment. Word animation can alter opacity, scale, glow, or reveal only.
3. Captions remain through speech across a cut; silent post-speech hold may be trimmed at the cut.
4. Placement comes before foreground compositing. A rejected occlusion decision leaves normal readable text.
5. New visual styling belongs in the normal renderer/pipeline, not a comparison-only renderer.

## Interfaces

| Interface | Use | Notes |
| --- | --- | --- |
| CLI | `python -m magic_hour_subtitles INPUT -o OUTPUT` | Standard product entry point; `cli.py` builds `PipelineConfig`. |
| Python | `run_pipeline(config, ...)` | `PipelineDiagnostics` captures completed-run observations. |
| Colab | `notebooks/Magic_Hour_Dynamic_Subtitles_Demo.ipynb` | Keep exposed controls aligned with CLI behavior. |
| Benchmarks | `scripts/generate_baselines.py`, `scripts/evaluate_benchmarks.py` | Real-media review workflow; generated artifacts are ignored intentionally. |

## Verification baseline

- 690 unittest cases passed locally on 11 September 2026 using `python -m unittest discover -s tests -q` from the repository virtual environment.
- CI installs and runs the suite on Windows, Linux, and macOS for Python 3.10 and 3.12.
- Tests cover style resolution, chunking, normalization/alignment contracts, rendering state, production placement, podcast stability, category policy, Creative Director V2, and pipeline wiring.

This audit did not re-render a fresh representative video. An encoded-output benchmark review is still the acceptance gate for rendering, model, timing, or visual-policy changes.

## Recommended upgrade sequence

### 1. Establish a current real-media release baseline

Run the tracked benchmark manifest with exact intended V3 options. Preserve metadata, inspect video, and write a small reviewed summary with source commit, command, runtime, and known visual failures.

Acceptance: each selected clip has an MP4, diagnostics/metadata, and human review; no degraded vision/compositing fallback is silently accepted in benchmark mode.

### 2. Make output artifact handling transactional

The compositor uses FFmpeg overwrite behavior, so an interrupted job can replace a successful output. Render to a sibling staging path and promote only after encoding and optional metadata/SRT writes complete.

Acceptance: a forced encoder/metadata failure preserves the previous MP4 and companion artifacts.

### 3. Unify configuration construction and diagnostics

CLI, notebook, and several scripts have overlapping configuration logic. Extract only the shared resolution/reporting required to describe the actual final configuration. Preserve public options and style compatibility fields.

Acceptance: CLI and benchmark metadata report identical resolved style/category/placement for the same input and flags.

### 4. Profile vision before optimising it

Vision samples frames, seeks repeatedly, runs segmentation, and retains maps. Historical runs suggest it is expensive, but the current release needs an apples-to-apples profile.

Acceptance: an optimization improves measured cost on the current baseline without changing safety decisions or a reviewed visual output.

### 5. Tighten edge-case media acceptance

Add small encoded-output smoke fixtures for VFR, multiple video streams, no audio, long single words, rapid cuts, and model-unavailable fallback.

Acceptance: supported inputs pass; unsupported inputs fail clearly and never leave a partial final artifact.

## Do not start with

- A renderer rewrite or a generic abstraction layer.
- More style experiments without the production renderer and a reviewed baseline.
- Placement changes intended to manufacture foreground effects.
- Removing legacy styles/chunkers before a compatibility decision.

## Related documents

- [README](../README.md) — current product entry point.
- [Current audit](../CODEBASE_AUDIT.md) — evidence and risk register.
- [Benchmark workflow](../benchmarks/README.md) — comparable review artifacts.
- [Automatic style architecture](AUTO_STYLE_ARCHITECTURE.md), [Creative Style Intelligence V1](CREATIVE_STYLE_V1.md), and [podcast placement V1.1](podcast-placement-v1.md) — subsystem detail and evaluation history.
