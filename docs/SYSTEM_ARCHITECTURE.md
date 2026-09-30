# System Architecture & Subsystem Contract

**Status:** Current Production Contract & Layer Specification  
**Date:** September 2026  
**Canonical Documentation Chain:** [README.md](../README.md) → [docs/SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md) → [docs/CREATIVE_ENGINE_ARCHITECTURE.md](CREATIVE_ENGINE_ARCHITECTURE.md)

**Explicit evaluation extension:** `PipelineConfig.design_system_evaluation` resolves the first deterministic Layer 3 DesignSystem through existing Layer 4/5 execution. Default production routing is unchanged. See [Day 17 implementation and measured limitations](DAY17_DESIGN_SYSTEM_EVALUATION.md); this entry remains evaluation-only and needs more tuning.

---

## 1. Purpose

This document specifies the current production runtime flow, subsystem layer contracts, decision precedence, and invariants of the Magic Hour subtitle engine. It documents the implemented 6-layer architecture (`_0_media` through `_5_render`).

For the long-term target creative architecture, Design System specifications, and LLM/VLM Creative Director designs, see the canonical companion document: **[docs/CREATIVE_ENGINE_ARCHITECTURE.md](CREATIVE_ENGINE_ARCHITECTURE.md)**.

---

## 2. Production Layer Architecture (Layers 0–5)

The production codebase is strictly organized into six decoupled domain layers under `src/`. Layers 0–5 define modular ownership boundaries rather than a rigid numeric sequential execution chain; runtime orchestration may interleave Layer 1 (understanding/vision) and Layer 2 (speech/chunking) stages based on pipeline dependency needs, while preserving strict dependency and ownership direction.

```text
Layer 0 — _0_media
Media I/O, container probing, 16 kHz audio extraction, frame sampling
        │
        ▼
Layer 1 — _1_understanding
Visual understanding, content classification, scene evidence,
faces/persons/products, format/category analysis
        │
        ▼
Layer 2 — _2_speech
ASR (faster-whisper), acoustic alignment (Wav2Vec2), transcript normalization,
phrase-aware chunking, prosodic pitch/energy/pause analysis
        │
        ▼
Layer 3 — _3_creative
Semantic prominence (primary_span/keyword_spans), creative direction,
style selection, typography intent, policy/candidate visual safety, motion intent
        │
        ▼
Layer 4 — _4_layout
Deterministic geometry, text measurement, line breaking,
wrapping, containment, bounding boxes, collision clamping
        │
        ▼
Layer 5 — _5_render
Deterministic rasterization (Pillow), animation execution,
compositing, FFmpeg muxing, post-export validation
```

---

## 3. Runtime Flow

`run_pipeline()` in `src/pipeline.py` is the end-to-end product orchestrator:

1. **Layer 0 (Media Ingest & Probe)**:
   - Probes `VideoInfo` via FFmpeg (`src/_0_media/ffmpeg.py`).
   - Extracts 16 kHz mono WAV audio.
   - Extracts representative video frames for visual analysis.
   - *Boundary Rule*: Layer 0 never composites subtitles and never makes styling decisions.

2. **Layer 2 (Speech ASR & Acoustic Alignment)**:
   - Transcribes audio locally using `faster-whisper` (`src/_2_speech/transcription.py`).
   - Optionally aligns words against supplied script text.
   - For English V3, refines word timing using Wav2Vec2 CTC forced acoustic alignment (`src/_2_speech/alignment.py`).
   - Normalizes numeric, abbreviation, and currency tokens (`src/_2_speech/transcript_normalizer.py`).
   - Analyzes acoustic prosody (pitch $F_0$, RMS energy, pauses) to generate word prominence evidence (`src/_2_speech/prominence.py`).

3. **Layer 1 (Multimodal Understanding & Scene Evidence)**:
   - Resolves semantic genre from transcript cues (`src/_1_understanding/semantic_genre.py`).
   - Optionally ranks visual category prototypes using local CLIP embeddings (`src/_1_understanding/visual_genre.py`).
   - Fuses signals into a structured `ContentStyleProfile` (`src/_1_understanding/content_profile.py`).
   - Resolves an immutable content/config `AnalysisManifest` and replays complete
     `FrameAnalysis[]` evidence from the safe persistent Layer 1 cache when the
     key matches (`src/_1_understanding/analysis_cache.py`). A miss or invalid
     artifact recomputes through `VisionAnalyzer` and atomically replaces it.
   - Runs `OccupancyDetectorRegistry` over the existing sampled `FrameAnalysis.gray_map` values to produce one immutable sparse `OccupancyTrack`; this performs no second video decode and loads no additional model.
   - Detects persons, faces, and scene cuts using YOLO segmentation and YuNet face detection (`src/_1_understanding/vision.py`).
   - *Hardening Rule*: Lower-body person segmentation components are filtered using relative fallback eligibility rules to prevent false head evidence.

4. **Layer 2 (Phrase-Aware Caption Chunking)**:
   - Chunks words into balanced phrases using the dynamic programming phrase chunker (`src/_2_speech/caption_chunker_v2.py`).
   - Enforces natural syntactic pause boundaries and optical line widths.

5. **Layer 3 (Creative Intent, Candidate Visual Safety & Mode Resolution)**:
   - Evaluates user-facing `SubtitleMode`:
     - **NORMAL Mode Guard**: If `config.subtitle_mode == SubtitleMode.NORMAL`, forces the `NORMAL_SUBTITLE` preset, defaults to `bottom-center-safe`, suppresses creative styling (`editorial_word_limit = 0`), and bypasses all category-specific creative routing. The sole automatic placement exception is a deterministic escape to `middle-center-safe` when high-confidence `FORBIDDEN` occupancy makes bottom illegal over the actual display interval.
     - **CREATIVE Mode**: Resolves content category to style profiles, selects category-aware presets (or `UNIVERSAL_FALLBACK` when unmapped), and resolves multi-token semantic phrase prominence (`primary_span`, `keyword_spans`).
   - Resolves placement policies and candidate visual safety: scores candidate zones against Layer 1 person/face evidence and the time-aware `OccupancyTrack` over the actual display interval (including hold tails), within the allowed vocabulary (landscape side-placement archetypes or portrait safe anchors `PORTRAIT_CANDIDATE_ANCHORS = (BOTTOM_CENTER_SAFE, MIDDLE_CENTER_SAFE)`).
   - Resolves motion intelligence and sequence coherence (`src/_3_creative/motion/`): evaluates `CaptionTreatmentPlan`, acoustic prosody, and inter-caption cadence transitions (`rapid_continuation`, `normal_cadence`, `reset_boundary`, `scene_cut_reset`), computing bounded sequence multipliers ([0.94, 1.06]) and attaching frozen, immutable `MotionStylePlan` contracts to `CaptionPlan`s before Layer 4. Layer 4 consumes these plans directly without semantic introspection.

6. **Layer 4 (Deterministic Layout, Containment & Geometry Resolution)**:
   - Measures font glyphs and calculates exact line breaks, wrapping, and fitting (`src/_4_layout/text_measurement.py`, `src/_4_layout/line_breaking.py`).
   - Enforces deterministic frame containment, collision margins, and bounding box resolution (`src/_4_layout/geometry.py`).
   - Compiles immutable `SubtitleState` frames.

7. **Layer 5 (Render, Composite & Export)**:
   - Rasterizes typography states using Pillow with optical baseline and letter-spacing offsets (`src/_5_render/renderer.py`).
   - Executes progressive word reveals, scale accents, and glow effects.
   - Evaluates optional behind-subject occlusion compositing.
   - Multiplexes rendered subtitle stream with original audio stream via FFmpeg (`src/_5_render/compositor.py`).
   - Validates duration, dimensions, and container integrity (`src/_5_render/export.py`), atomically promoting the staged MP4.

---

## 4. Decision Precedence

```text
Manual User Flags (--subtitle-mode, --caption-style-preset, --content-category, --layout-position)
                                    ↓
                 SubtitleMode Resolution (NORMAL vs CREATIVE)
                                    ↓
              [NORMAL Mode: Bottom-Center Default + Middle Safety Escape]
                                    ↓
              [CREATIVE Mode: Multimodal Classification & Profiling]
                                    ↓
              [Creative Policy: Category Presets / UNIVERSAL_FALLBACK]
                                    ↓
                    Layer 4 Safe Geometry & Collision Filtering
                                    ↓
                      Layer 5 Deterministic Render & Export
```

*Explicit user configuration always takes strict precedence over automated heuristics.*

---

## 5. Subsystem Ownership Contracts

| Subsystem | Owner Package | Authoritative Contract | Strictly Forbidden |
|---|---|---|---|
| **Media I/O (L0)** | `src/_0_media/` | Demuxes audio, probes video container, extracts frame buffers. | **Never composites video or subtitles.** |
| **Understanding (L1)** | `src/_1_understanding/` | Emits factual evidence: detected boxes, scene cuts, genre classification; owns content-addressed persistence and replay of that evidence. | **Never selects typography, colors, or layout coordinates.** |
| **Speech (L2)** | `src/_2_speech/` | Emits source words, timestamps, chunked phrases, acoustic prominence scores. | **Never determines visual font size, margins, or rendering parameters.** |
| **Creative (L3)** | `src/_3_creative/` | Emits creative intent: semantic phrase prominence, style preset, motion/palette rules, placement policies, and visual candidate safety (scoring candidate zones). | **Never calculates pixel coordinates or renders pixels.** |
| **Layout (L4)** | `src/_4_layout/` | Calculates exact text measurements, line wrapping, safe spatial bounding boxes, frame containment, and collision clamping. | **Never chooses creative direction, font families, or color palettes.** |
| **Render (L5)** | `src/_5_render/` | Rasterizes subtitle frames, executes animations, composites over video, encodes final MP4. | **Never makes placement decisions.** Draws exactly what Layer 4 specified. |

---

## 6. Core Production Invariants

1. **NORMAL Mode Stability**: Normal mode guarantees deterministic, conventional `bottom-center-safe` placement and body-only typography. Only high-confidence `FORBIDDEN` occupancy can trigger a safety escape to `middle-center-safe`; this is not creative/adaptive placement, and an all-forbidden result is explicitly degraded with deterministic least-bad selection.
2. **Anchor Stability**: A continuously visible caption block maintains a single spatial anchor throughout its entire display segment. Animated word reveals alter opacity, scale, and glow—never the base coordinates.
3. **No Top Anchors in Production**: Standard production candidate generation excludes all top/upper anchors. Any manual top anchor request normalizes safely to `bottom-center-safe`.
4. **Cut-Aware Hold Trimming**: Continuous speech flows uninterrupted across camera cuts; only silent post-speech holds are cleanly trimmed at cut boundaries to prevent visual jumps.
5. **Placement Precedes Occlusion**: Text is placed in safe visual regions before evaluating behind-subject occlusion. Overlap is never an optimization goal.
6. **Universal Fallback vs. Normal**:
   - `NORMAL` is an intentional user choice for conventional subtitles.
   - `UNIVERSAL_FALLBACK` is an automated safety fallback within Creative mode when category confidence is low.
7. **Transactional MP4 Promotion**: Video encodes to a temporary staging path and promotes only after container, audio, and duration validation succeed.

---

## 7. Related Documentation

- **[README.md](../README.md)**: Product overview, quickstart CLI commands, and local Web Studio guide.
- **[docs/CREATIVE_ENGINE_ARCHITECTURE.md](CREATIVE_ENGINE_ARCHITECTURE.md)**: Canonical target architecture, Design System specifications, seeded determinism, and migration roadmap.
- **[docs/PHASE_1A_ANALYSIS_CACHE.md](PHASE_1A_ANALYSIS_CACHE.md)**: Implemented manifest, persistent replay contract, invalidation behavior, diagnostics, and measured cold/warm performance.
- **[docs/FONT_LIBRARY.md](FONT_LIBRARY.md)**: Bundled 292 font faces, licensing, and typography pairing guide.
- **[CODEBASE_AUDIT.md](../CODEBASE_AUDIT.md)**: Repository verification metrics, test coverage, and risk register.

---

## 8. Phase 2E — Unified Creative Plan

### Stage 1: Canonical Contract & Ownership Freeze (COMPLETE)
- **Status**: Implemented (`src/_3_creative/creative_plan.py`).
- **Purpose**: Defines unified, immutable `CreativePlan` specifications (`schema_version = "creative_plan.v1"`).

### Stage 2: Deterministic CreativePlan Compiler & Shadow Equivalence (COMPLETE)
- **Status**: Implemented (`src/_3_creative/planning/creative_plan_compiler.py`).
- **Purpose**: Consolidates Layer 3 creative decisions into canonical `compile_creative_plan(...) -> CreativePlan` compiler.

### Stage 3: Production Authority Migration & CreativePlan Cutover (COMPLETE)
- **Status**: Implemented (`src/pipeline.py`, `src/_3_creative/planning/creative_plan_compiler.py`).
- **Authority**: `compile_creative_plan(...)` promoted to canonical Layer 3 production authority for Creative V3.

### Stage 4: Deterministic Serialization, Portable Assets & Offline Replay (COMPLETE)
- **Status**: Implemented (`src/_3_creative/creative_plan_io.py`, `src/_3_creative/creative_plan_replay.py`).
- **Serialization Contract**:
  - Deterministic JSON serializer (`save_creative_plan`, `creative_plan_to_dict`) with canonical key ordering, UTF-8 encoding, and SHA-256 fingerprint verification (`compute_plan_fingerprint`).
  - Strict schema gating (`schema_version = "creative_plan.v1"`). Future or unknown schemas fail immediately with `CreativePlanSchemaError`.
  - Machine-local font paths are excluded from serialization in favor of portable `FONT_REGISTRY` keys.
  - Runtime Layer 2 speech objects in `PlacementPlan.caption_plan` and acoustic `motion_factors` are excluded; all execution-affecting attributes are serialized directly.
- **Offline Replay Authority**:
  - `build_states_from_creative_plan(...)` and `render_from_creative_plan(...)` execute Layer 4 Layout and Layer 5 Rendering from a serialized or in-memory `CreativePlan` without invoking Whisper ASR, Wav2Vec2 CTC alignment, YOLO/CLIP vision models, or LLM planning.
  - Verified 100% round-trip execution equivalence across all 8 canonical benchmark videos (413 captions, 6,412 states, 0 direct-vs-replay mismatches).

### Stage 5: Finalization, Freeze & Production Readiness (COMPLETE)
- **Status**: Verified and Frozen (`tests/test_creative_plan_stage5_audit.py`).
- **Production Audit**: Full architectural audit confirming unidirectional data flow and zero post-compilation mutations. All dataclasses (`CreativePlan`, `CreativeCaption`, `CreativeTypographyPlan`, `CreativePlanDegradation`, `CreativePlanProvenance`, `VisualStylePlan`, `CaptionTreatmentPlan`, `VideoStyleBible`, `MotionStylePlan`, `MotionSequencePlan`, `PlacementPlan`) are strictly `frozen=True`.
- **Determinism**: Verified bit-for-bit repeatability across repeated plan compilation, serialization, and layout state generation.
- **Fresh-Process Isolation**: Verified that saved `CreativePlan` JSON artifacts replay in completely independent subprocesses without loading ML/intelligence libraries (`torch`, `whisper`, `transformers`).
- **Historical Regression Snapshot**: The count recorded during this audit is
  not a current health metric. Run `python -m pytest -q` for the current result.

---

## 9. CreativePlan Production Contracts & Invariants

### 1. CreativePlan Lifecycle
```text
Layer 0 Media Probe + Layer 1 Vision Evidence + Layer 2 Speech Prominence
                              │
                              ▼
                       CreativeContext
                              │
                              ▼
                  compile_creative_plan()
                              │
                              ▼
            Immutable CreativePlan (schema: creative_plan.v1)
                  │                       │
      [Optional Serialization]            │ [Direct Execution]
                  │                       │
         save_creative_plan()             │
                  │                       │
         load_creative_plan()             │
                  │                       │
      validate_creative_plan() ◄──────────┘ (Validation Gate)
                  │
     resolve_creative_plan_assets() (Font Registry Check)
                  │
                  ▼
    creative_plan_to_layout_input() (Thin Runtime Adapter)
                  │
                  ▼
         Layer 4: LayoutEngine (build_dynamic_states)
                  │
                  ▼
         Layer 5: Renderer / compose()
```

- **Layer 1 (Understanding)** owns factual scene evidence (faces, persons, cuts, occupancy).
- **Layer 2 (Speech)** owns acoustic timing, transcription words, and acoustic prosody.
- **Layer 3 (Creative)** owns semantic prominence, styling bible, typography pairing, spatiotemporal placement policies, and motion sequences. `compile_creative_plan()` is the sole creator of the plan.
- **Layer 4 (Layout)** owns geometric line breaks, text bounding boxes, spatial containment, and margin collision clamping. Layout NEVER invents fonts, colors, or animations.
- **Layer 5 (Render)** owns pixel rasterization, progressive reveals, glow blits, and video muxing. Render NEVER modifies layout coordinates or styles.

### 2. Replay Contract
- **Guaranteed**:
  - Bit-for-bit deterministic `SubtitleState` reproduction across time, coordinate space (X/Y), word boundaries, typography roles, colors, glows, and motion profiles.
  - Zero calls to ML inference models (Whisper, Wav2Vec2, YOLO, YuNet, CLIP, LLMs).
  - Source media identity guarding: source video duration must match `plan.video_duration` within tolerance ($\Delta \le 2.0s$).
- **NOT Guaranteed**:
  - Independent media transcoding or frame rate changes (composite depends on original video frames).
  - Replay across environments where required font assets are absent from `FONT_REGISTRY`.

### 3. Asset Contract & Fallback Transparency
- `CreativeTypographyPlan` records both the requested font identity (`pairing_key`, `primary_font_key`, `highlight_font_key`, `numeric_font_key`) and the resolved local filesystem paths.
- `resolve_creative_plan_assets(plan)` verifies asset presence prior to execution. If an asset is missing or unresolved, it raises `MissingCreativePlanAssetError` with full role and key diagnostics.
- The system NEVER silently substitutes a fallback font while falsely claiming the requested font was used.

### 4. Remaining Legacy Paths & Rationale
1. `execute_design_system()`: Explicit evaluation selector (`PipelineConfig.design_system_evaluation`) for isolated design system benchmarking.
2. `build_editorial_states()`: Dedicated preset path for short-form podcast editorial formats.
3. `placement_engine="legacy"`: Safe conventional fallback for legacy/non-spatiotemporal pipelines.
4. `creative_plan_to_layout_input()`: Internal compatibility bridge between canonical Layer 3 `CreativePlan` dataclasses and existing Layer 4 `LayoutEngine` inputs (`CaptionPlan`, `PlacementPlan`, `StyleConfig`).

### 5. Freeze Boundary
After Phase 2E:
- `CreativePlan` is the authoritative creative execution contract for dynamic subtitles.
- Downstream execution layers (`LayoutEngine`, `Renderer`) MUST consume pre-compiled creative decisions from `CreativePlan` without inventing, modifying, or reinterpreting creative intent.
- The subject-aware palette is a documented, bounded post-planning exception:
  Layer 3 selects an accent and applies accent/weight styling to resolved states
  before rasterization. It does not alter timing, placement, or geometry. Other
  downstream layers must not reinterpret creative intent. Integrating this
  palette decision into the immutable `CreativePlan` remains a consistency goal;
  see [palette behavior](subject-aware-palettes.md).

---

### Target Migration Roadmap
- **Stage 1 — Canonical contract**: COMPLETE
- **Stage 2 — Deterministic compiler**: COMPLETE
- **Stage 3 — Production cutover**: COMPLETE
- **Stage 4 — Serialization & replay**: COMPLETE
- **Stage 5 — Finalization & freeze**: COMPLETE
