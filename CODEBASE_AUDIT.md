# Codebase audit — 15 September 2026

> Historical snapshot of commit `71e6b24`, not a current repository audit.
> Inventory, test counts, risk status, and recommendations below describe that
> inspected revision only. See the root README and `docs/README.md` for current
> entry points; verify current behavior against source and tests.

## Executive assessment

Magic Hour is a substantial local video-captioning application, not a caption-rendering prototype. The tracked product path now includes transcription and acoustic alignment, deterministic and contextual caption planning, content-aware style policy, scene-aware placement, optional foreground compositing, transactional MP4 generation, replayable creative plans, a local browser studio, benchmark tooling, and a large deterministic regression suite.

At the inspected revision, **1,169 pytest tests and 153 unittest subtests passed** on that Windows environment. The production safety invariants for upper placements, stable anchors, and cut-tail trimming were covered. Output promotion was transactional. The risks identified at that revision were:

1. absence of a current automated CI gate;
2. release evidence that is local, ignored, and partly older than the latest implementation;
3. a new web server with no dedicated tests and several trust-boundary/lifecycle weaknesses;
4. local-model quality, latency, resource use, and fallback rates that are not yet release-gated;
5. configuration and documentation drift across CLI, Python, web, notebook, and benchmark interfaces.

The next milestone should be a reproducible release gate, not another renderer or model layer.

## Audit scope and evidence

This audit describes the working tree based on commit `71e6b24`, including the package-wide `src` rename fixes and speech-prominence integration documented below. It inspected the tracked package, web application, scripts, tests, benchmark manifests, dependency metadata, repository history since the previous audit, and available ignored run artifacts. Active input-video references now use the canonical copies under `assets/inputs/`.

### Repository inventory

| Area | Current size | Role |
| --- | ---: | --- |
| `src/` | 58 Python files | Installable runtime package |
| `scripts/` | 59 Python files | Benchmarks, evaluations, demos, and experimental planners/editors |
| `tests/` | 61 test modules | Unit and integration regression suite |
| `web/` | 1 Python server + HTML/CSS/JS, about 2.1k lines | Local browser studio and job orchestration |
| Tracked repository | 559 files, about 88.4 MB in the worktree | Fonts and one benchmark clip dominate binary size |

The package has 131 classes and 456 functions. The largest production modules are `layout.py` (about 1,952 lines), `pipeline.py` (about 948), `podcast_placement.py` (about 911), `placement.py` (about 844), and `creative_planning/provider.py` (about 780). These are not automatically defects, but they are the highest-change-risk areas.

### Verification performed for this audit

| Check | Result |
| --- | --- |
| Working tree before this implementation | One pre-existing tracked benchmark-video deletion; prior classifier changes committed as `e58c843` |
| Test collection | 1,169 tests collected |
| Full local test run | 1,169 passed; 153 subtests passed; 43.07 seconds |
| Test warnings | Two uses of deprecated Pillow `Image.getdata`; removal is scheduled for Pillow 14 |
| Benchmark environment | Ready on Python 3.12.14; FFmpeg 7.1, faster-whisper 1.2.1, CTranslate2 4.8.2, Ultralytics 8.4.138, OpenCV 5.0.0, Pillow 12.3.0, NumPy 2.5.2 |
| Accelerator visibility | CTranslate2 reports one CUDA device |
| Benchmark manifest | Valid; all three input clips present |
| Multi-axis development benchmark | 8/8 semantic format, 8/8 category, 7/8 presentation, 8/8 visual character, 8/8 tone; speaker mode 0/8 because diarization is not implemented |
| Phase 1 + 2 real-video wiring | 8/8 videos passed; 1,568/1,568 words scored, 93 prominent words across 411 captions, timing preserved, renderer metadata attached |
| Comparison artifacts | VEED reference missing for `asus_product_tech`; other two references present |
| Package build | Not run: the current virtual environment does not contain the `build` frontend |
| Fresh encoded benchmark | Not run; the fresh six-video pass evaluated analysis/routing only, not rendered output |

No lint, static type, security, coverage, frozen-executable, or cross-platform gate is configured in the current repository.

## Current product architecture

### Runtime flow

`run_pipeline()` in `src/pipeline.py` is the central orchestrator:

1. Validate paths and read video metadata.
2. Transcribe locally with faster-whisper; optionally align to supplied text.
3. Normalize numeric/text tokens and, for speech-anchored V3, refine timing acoustically.
4. Resolve semantic format/category from transcript evidence, presentation/layout from visual evidence, podcast compatibility from both, and palette from tone plus measured visual character.
5. Chunk words with the greedy or opt-in dynamic-programming phrase chunker and build semantic caption plans.
6. Apply deterministic Creative Director V2 styling and optional acoustic prosody.
7. Analyze sampled video frames when smart placement or foreground compositing needs YOLO/clutter/cut evidence.
8. Select general or podcast placement, enforce production-safe geometry, and trim silent post-speech tails at cuts.
9. Optionally run local contextual Creative Planning V2 with text/VLM observations, strict validation, bounded review/repair, and deterministic V3 fallback.
10. Rasterize caption states with Pillow, encode through FFmpeg, and atomically promote the staged MP4.
11. Optionally write SRT and emit `PipelineDiagnostics`.

### Ownership boundaries

| Boundary | Main owners | Assessment |
| --- | --- | --- |
| Media I/O | `ffmpeg.py`, `compositor.py` | Clear subprocess boundary; final MP4 is staged before replacement |
| Speech and timing | `speech/transcription.py`, `speech/alignment.py`, `speech/prosody.py`, `speech/prominence.py` | Separated from display cleanup and layout |
| Caption semantics | chunkers, `caption_analysis.py`, semantic modules | Deterministic core with coverage invariants |
| Style policy | profile, selector, preset, creative director modules | Rich but high-coupling due to legacy version flags and multiple policy layers |
| Contextual AI | `creative_planning/` | Versioned contracts, bounded outputs, local cache/replay, existing renderer remains authoritative |
| Geometry | `layout.py`, placement modules | Safety-focused; large modules carry significant regression risk |
| Pixel rendering | `renderer.py`, `compositor.py` | Correctly downstream of policy and geometry |
| Interfaces | CLI, Python API, web studio, notebook | Functional but defaults/reporting are not unified |
| Evaluation | `scripts/`, `benchmarks/`, `tests/` | Properly outside core runtime; status of older scripts is not always obvious |

Dependency direction is generally sound: models/utilities feed domain planners, which feed pipeline orchestration. Core package code does not import benchmark scripts. Contextual planning compiles into the existing layout/renderer instead of creating a parallel rendering stack.

## Production behavior and invariants

The following repository-wide caption rules are present in code and tests:

- Normal production candidate generation excludes top/upper anchors.
- Explicit top/upper requests are normalized to `bottom-center-safe`.
- A continuously visible caption segment owns one base placement; word animation changes appearance, not base coordinates.
- Active speech remains stable across cuts; silent post-speech hold can be shortened at a cut.
- Placement is resolved before behind-subject occlusion.
- Invalid or unavailable contextual-model output falls back to deterministic V3 states.
- Contextual model output is constrained to registered fonts, bounded palettes/compositions/scales, known caption IDs, source word spans, allowed anchors, and referenced observations.
- Creative replay fingerprints the source bytes and caption timeline before accepting a saved plan.

These invariants are one of the strongest parts of the project. They are encoded in runtime validation rather than existing only as documentation.

## Subsystem status

| Subsystem | State | Current evidence and limitation |
| --- | --- | --- |
| CLI | Production entry point | Defaults to V3 dynamic captions with AI creative + vision enabled; broad test coverage, but default behavior is heavier than the README examples imply |
| Python API | Integrated | `PipelineConfig`, `run_pipeline`, callbacks, and `PipelineDiagnostics` provide usable embedding boundaries |
| Transcription | Integrated | Local faster-whisper with CUDA/CPU configuration; real accuracy remains model/media dependent |
| Acoustic timing | Integrated for speech-anchored flow | Wav2Vec2 refinement and fallback behavior tested; model startup/runtime is environment-sensitive |
| Caption chunking | Integrated | Greedy production path and opt-in global phrase-aware path both retained for compatibility |
| Classification | Integrated, opt-in | Profile schema V2 separates transcript-owned semantic format from visual presentation. On six labelled development videos it scored 6/6 semantic format/category, 5/6 presentation, 6/6 visual character, and 6/6 tone. Speaker mode remains UNKNOWN without diarization. These are development results, not holdout evidence. The older visual-only result remains 23/31 with no sealed holdout. |
| Deterministic creative policy | Integrated | Content profiles, presets, Creative Director V2, semantic font roles, word-level acoustic prominence, effects, and motion feed the normal renderer |
| Contextual Creative Planning V2 | Integrated and default in CLI V3 | Local Ollama or Transformers backend, atomic response cache, strict contracts, replay, and optional review; quality/latency still variable |
| Scene-aware placement | Integrated | General and podcast planners use reduced visual maps and conservative fallback |
| Podcast short/long form | Integrated | Duration routing, short editorial policy, and long-form speaker-adjacent planning exist; some docs/docstrings still call these paths evaluation-only |
| Behind-subject compositing | Integrated, explicit opt-in | Failure falls back to normal captions; real-video mask quality is not certified by unit tests |
| Encoding | Integrated | Staged sibling output prevents a failed encode from replacing a known-good final MP4 |
| Web studio | Newly integrated in source checkout | Upload/sample selection, presets, progress logs, reload resume, range streaming, and cooperative cancel; no automated web/server tests |
| Notebook | Present | Not verified in this audit and likely susceptible to default/configuration drift |
| PyInstaller spec | Present | Frozen application was not built or exercised |

## Contextual AI assessment

The contextual path is structurally conservative:

- model loading is lazy;
- backend/model resolution is explicit (`CREATIVE_BACKEND`, model variables, or config);
- requests are cached by version, backend, model, prompt, payload, and images;
- prompt output is treated as untrusted data;
- batches, output tokens, wall-clock budget, review count, and repair passes are bounded;
- invalid, omitted, unsafe, or unavailable treatments retain deterministic V3 captions;
- plans and diagnostics are saved beside the intended output for replay and analysis.

However, this path is not yet a predictable release feature. The 13 September canonical report recorded **zero accepted treatments** across its runs because the then-used local inference path exhausted a 4 GB GPU, often spending 96–289 seconds before fallback. Newer ignored local web artifacts show real improvement: the latest inspected `asus_product_tech` run applied 17/34 treatments in 262.235 seconds, fell back on 17/34, rejected nine for `safe_region`, and recorded eight missing model responses. This demonstrates integration, not stable quality or latency.

The correct release metric is therefore not “model call succeeded.” It is per-video accepted-treatment rate, omission rate, normalization rate, safety-rejection rate, fallback rate, model/backend/device, peak memory, contextual-planning time, total render time, and human visual review.

## Web studio assessment

The web studio is a useful local interface but is currently a development server, not a hardened service.

### Healthy behavior

- Binds to `127.0.0.1` by default.
- Uses background worker threads so polling and media playback remain responsive.
- Exposes source samples, uploaded media, preset metadata, status/logs, result diagnostics, and byte-range video streaming.
- Caps declared uploads at 250 MB and sanitizes uploaded filenames.
- Checks cancellation from pipeline progress callbacks and exposes live stage heartbeat text.

### Risks

- No tests directly exercise `web/server.py`, its request handlers, uploads, range semantics, cancellation races, restart behavior, or frontend API integration.
- Jobs exist only in process memory. A server restart loses active/recent state even though artifacts may remain on disk.
- Cancellation is cooperative and progress-bound. The API marks a job cancelled immediately, but it does not interrupt a currently blocking model/transcription call or terminate an FFmpeg subprocess.
- `/api/generate` accepts any existing local path supplied by the client. This is acceptable only under the localhost trust assumption; binding to a non-loopback host would expose local-file processing.
- CORS is `*` and there is no authentication or CSRF/origin check. Again, the design relies on localhost-only use.
- The media containment check uses string-prefix comparison on resolved paths rather than a path ancestry operation. It should be replaced before treating the server as a trust boundary.
- Uploaded content is accepted even if metadata probing fails, allowing invalid files into the job flow.
- `cgi` is imported but unused; that standard-library module is removed in Python 3.13 while project metadata currently allows any Python `>=3.10`.
- The web application is not included in the setuptools package data. `scripts/run_web.py` is consequently a source-checkout interface, not an installed-package guarantee.

Do not expose this server beyond loopback until input containment, origin/auth policy, resource limits, cancellation semantics, and tests are addressed.

## Testing and release engineering

### Strengths

- 1,169 passing tests cover style versions, timing, chunking, transcript normalization, typography, composition, placement, occlusion, podcast behavior, classification, multi-axis routing, word prominence, creative direction/planning, production defaults, and pipeline wiring.
- Tests are fast enough for every-change execution on this machine (33 seconds).
- Pure logic is tested without requiring external APIs or live model downloads.
- `tests/conftest.py` stabilizes platform typography behavior.
- Benchmark scripts record configuration, diagnostics, stage timing, placement, classification, output metadata, and sample-frame paths.

### Gaps

- The GitHub Actions workflow cited by the previous audit was removed on 14 September. There is currently **no tracked CI configuration**.
- No coverage threshold or coverage report is configured.
- No formatter, linter, type checker, dependency audit, or security scanner is configured.
- Web/server behavior is untested.
- Most pipeline integration tests mock expensive media/model boundaries; they do not prove real encoded output on every change.
- There is no compact tracked smoke-fixture matrix for no-audio, variable frame rate, multiple streams, unusual frame rates, corrupt upload, interrupted encode, or server cancellation.
- The two Pillow warnings identify a small known forward-compatibility task.

The removed CI gate is the highest-leverage release regression. The present suite is valuable only when it is run consistently.

## Benchmark and real-media evidence

The tracked three-video manifest is valid and all inputs are available in the inspected checkout. The broader canonical script also has ignored local outputs from 13 September covering product-tech, podcast/interview, talking-head, social reaction, cinematic story, and a difficult Tom Holland clip.

Those artifacts are useful but do not certify the current commit:

- they predate the latest Creative V2 and web changes;
- they are ignored and therefore not durable release evidence;
- the canonical summary recorded contextual-AI fallback for every run at that time;
- `cinematic_story` and `tom_holland_edge_case` failed the script's output-integrity criterion because output FPS was normalized to 30 rather than preserving 23.98/25.9 input FPS;
- generated sample-frame lists were empty in the recorded summary, so visual acceptance was not captured there;
- no checked-in human review ties a reviewed artifact to a commit/configuration/model tuple.

The benchmark harness is capable, but the release process around it is incomplete.

## Dependencies, assets, and packaging

### Current dependency posture

Runtime metadata and `requirements.txt` agree on the main packages: Click, faster-whisper, Transformers `<5`, Pillow, Rich, FFmpeg resolver packages, NumPy, headless OpenCV, and Ultralytics. Most dependencies have no lower/upper pin, and there is no lock or constraints file. That makes clean-environment reproduction and binary compatibility vulnerable to upstream changes, especially across NumPy, OpenCV, Torch/Transformers, Ultralytics, FFmpeg packages, and Pillow.

The installable package correctly includes nested font assets. It does not include the web UI, benchmark assets, scripts, or notebook. That boundary is acceptable if documented as intentional; it is currently implicit.

### Asset posture

- Canonical user-supplied evaluation videos now live under ignored `assets/`; active manifests and script defaults no longer depend on the removed duplicate Asus clip under `benchmarks/inputs/`.
- Font source/license metadata is present and the library has dedicated tests.
- Local model weights (`*.pt`) and generated videos/plans/caches are ignored, preventing accidental commits.
- Ignored output directories contain useful current evidence, but ignored evidence should not be the only record of release acceptance.

## Documentation accuracy

Documentation coverage is broad, but the main documents are no longer mutually consistent.

Known drift at this commit:

- `README.md` still advertises 690+ tests rather than 1,169.
- `docs/SYSTEM_ARCHITECTURE.md` still claims cross-platform GitHub Actions CI, which no longer exists.
- `docs/creative-planning/README.md` says contextual planning is opt-in, CPU-only, defaults to Qwen/SmolVLM, batches 24 captions, and uses `--style-version`; current CLI defaults AI creative/vision on for V3, defaults to Ollama `llama3.2`/`moondream`, batches four targets, and uses `--style`.
- Creative-planning validation counts in subsystem docs are historical snapshots and disagree with the current suite.
- Podcast placement documentation/docstrings still use “evaluation-only” language although the pipeline routes production podcast content through those planners.
- The root README does not document the new web studio or its source-checkout/local-only boundary.
- `docs/SYSTEM_ARCHITECTURE.md` still lists transactional output handling as future work even though `compositor.py` now stages and promotes output.

Historical evaluation documents should remain historical, but each should clearly carry an “as evaluated on” date/commit. Product entry-point docs should be updated whenever defaults or supported interfaces change.

## Prioritized risk register

| Priority | Risk | Evidence | Required action / acceptance |
| --- | --- | --- | --- |
| P0 | No automated CI gate | No tracked `.github` workflow or equivalent; suite only proved locally | Restore CI for supported Python/OS matrix; run pytest and a packaging/import smoke test on every change |
| P0 | No current durable release baseline | Latest outputs are ignored/local; canonical report predates current commit and had missing review frames | Check in a small report containing commit, exact config, model/backend/device, diagnostics summary, integrity results, timings, and human review links/checksums |
| P1 | Web studio lacks trust-boundary and lifecycle tests | New 673-line server has no direct test references | Add handler/service tests for containment, upload validation, range requests, cancellation races, concurrent jobs, restart semantics, and failure cleanup |
| P1 | Local AI is default but quality/latency is fallback-heavy | Latest inspected run accepted 17/34 after ~262 s; older canonical path fell back completely under 4 GB GPU pressure | Define release thresholds and a resource-aware backend policy; report fallback/omission/rejection and latency prominently |
| P1 | Existing canonical integrity failures | Non-30 FPS inputs were emitted at 30 FPS and failed the harness criterion | Decide and document FPS contract; preserve source cadence or update the acceptance rule only with explicit timing/quality evidence |
| P1 | Interface/default drift | CLI, Python defaults, web config, notebook, benchmark script, and docs construct overlapping configurations | Add one resolved-config reporting contract and parity tests across CLI and web; do not introduce a generic configuration framework |
| P1 | Dependency reproducibility is weak | Broad unpinned runtime dependencies; no constraints/lock; no clean package build in this audit | Define supported Python versions and maintain a tested constraints file or lock strategy; add wheel/sdist build gate |
| P2 | Web cancellation is not hard cancellation | Cancellation is observed only through callbacks | Surface “cancelling” separately; add cancellation tokens/subprocess termination at safe boundaries and prove no final artifact/status race |
| P2 | In-memory jobs and unbounded retention | Job state disappears on restart; jobs/logs/uploads are never pruned | Add bounded retention and minimal persisted job metadata if resume across restart is a product requirement |
| P2 | Large core modules concentrate risk | Layout and placement modules are 844–1,952 lines | Refactor only around proven ownership seams while adding characterization tests; avoid broad rewrites |
| P2 | Degraded runtime is permissive | Vision, prosody, contextual AI, and occlusion can safely fall back | Add strict benchmark/release mode that fails or flags degraded execution instead of silently accepting it |
| P2 | Documentation is materially stale | Incorrect defaults, commands, counts, CI, and implementation status | Refresh entry-point docs and label evaluation snapshots with date/commit |
| P3 | Pillow API deprecation | Two warnings in current suite | Replace test-only `getdata()` usage before Pillow 14 |
| P3 | Python 3.13 web incompatibility | Unused `cgi` import; metadata has no upper bound | Remove import and explicitly test/document supported Python versions |

## Recommended execution plan

### 1. Re-establish the automated gate

Restore CI first because the 33-second suite is already cheap. Run the supported Python matrix, `pytest -q`, CLI import/help smoke, and wheel/sdist build. Add one loopback web smoke test. Do not block this step on full model/video rendering.

### 2. Define and capture the current release baseline

Use a small representative subset: portrait product-tech, landscape podcast, visually busy footage, and a non-30-FPS clip. Record:

- commit and clean-tree state;
- exact resolved configuration;
- source/output metadata and integrity;
- model/backend/device and versions;
- stage and total latency;
- peak CPU/GPU memory where practical;
- classification result/confidence;
- AI requested/applied/normalized/omitted/rejected/fallback counts;
- placement/occlusion fallback state;
- distributed review frames and a short human decision.

Acceptance is a checked-in report, not checked-in generated video.

### 3. Harden the web boundary

Keep the server local-first. Constrain generation inputs to uploads and approved benchmark roots, replace lexical path-prefix checks, validate uploaded media before accepting it, test ranges and request sizes, make cancellation state truthful, and prevent unbounded job/upload retention. Only then consider non-loopback binding.

### 4. Make local AI predictable

Use baseline evidence to choose a default backend/device policy that fits available memory. Establish maximum planning time and minimum treatment coverage, preserve deterministic fallback, and make degraded output visible in CLI/web results. Do not weaken safety validation to increase acceptance rate.

### 5. Resolve media cadence and packaging contracts

Decide whether output FPS must match source FPS or whether a normalized cadence is intentional. Add compact encoded fixtures for unusual cadence and no-audio/corrupt cases. Build and install the wheel in a clean environment, then explicitly document which interfaces are package-supported versus source-checkout-only.

### 6. Refresh product documentation

Update README, system architecture, creative-planning guide, and podcast status after behavior decisions are fixed. Keep historical evaluation documents immutable except for clear snapshot labels and links to current product docs.

## Explicit non-findings and audit limits

- No failing automated test was found.
- No uncommitted source change or accidentally tracked generated model/video artifact was found before this audit edit.
- The previous output-overwrite risk is no longer active: MP4 encoding targets a sibling staging directory and promotes only after success.
- No cloud API or credential requirement exists in the inspected production path; local model backends may still download models when configured for Transformers.
- This audit did not claim visual quality, transcript accuracy, model quality, cross-platform behavior, frozen-binary behavior, browser compatibility, or production web security.
- Existing ignored runs were inspected for engineering evidence but were not rerun and may not represent the final commit.
- Large experimental/evaluation modules were not promoted to production merely because they exist under `scripts/` or carry old design documentation.

## Current completion gate

Before the next major feature is considered complete:

1. the full test suite passes in CI;
2. package build/install smoke passes;
3. the selected real-media baseline passes integrity checks with no unexplained degraded stage;
4. AI treatment acceptance/fallback and runtime meet documented thresholds or the deterministic mode is selected explicitly;
5. review frames are inspected for timing, glyph bounds, placement continuity, cut behavior, contrast, and subject safety;
6. web changes have request/lifecycle tests if the web interface is affected;
7. the resolved configuration and relevant documentation match the shipped behavior.

Until these gates exist, the system is feature-rich and locally well-tested, but not yet release-disciplined.
