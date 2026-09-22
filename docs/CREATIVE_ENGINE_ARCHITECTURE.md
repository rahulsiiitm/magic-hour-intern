# Canonical Creative Subtitle Engine Architecture

**Status:** Canonical Target Architecture & Current Implementation Baseline  
**Date:** September 2026  
**Applies to:** Entire Repository  
**Document Authority:** Authoritative reference for subtitle modes, creative direction, design systems, placement, and system boundaries.

**Placement migration status:** [Scene-aware spatiotemporal placement architecture](SPATIOTEMPORAL_PLACEMENT_ARCHITECTURE.md) records the spatiotemporal placement engine migration. Stages A–E are complete and implemented; Stage F controlled opt-in pipeline integration is implemented with validation in progress. Production default remains `placement_engine="legacy"`, with `placement_engine="spatiotemporal"` available as an explicit opt-in migration and evaluation route.

**Implemented evaluation milestone:** `cinematic_kinetic_editorial_v1 / motorsport_red` now has immutable grammar, deterministic policy resolution, scoped composition/placement and existing Layer 4/5 execution. Selection is explicit and evaluation-only; no CreativeDirector or automatic category routing was added. See [Day 17 evidence and remaining tuning](DAY17_DESIGN_SYSTEM_EVALUATION.md).

---

## 1. Executive Summary & Core Philosophy

This document defines the production and target architecture for the Magic Hour subtitle engine. It establishes one coherent, permanent design unifying the existing 6-layer implementation with the newly finalized product philosophy.

### The Core Paradigm

> # NORMAL is rule-driven.
> # CREATIVE is policy-driven.

The engine serves two distinct user intents with fundamentally different contracts:

1. **NORMAL Mode** is deterministic, safe, readable, stable, and conventional. It prioritizes consistency over originality, placing standard subtitles at `bottom-center-safe` with body-only typography, suppressed word-level prominence, and minimal motion. Its sole automatic placement exception is a safety escape to `middle-center-safe` when high-confidence `FORBIDDEN` occupancy makes bottom illegal. Normal mode is an explicit user choice; it does not depend on video genre.
2. **CREATIVE Mode** is expressive, content-aware, and policy-driven. Creativity is subjective and **cannot be globally constrained by one universal aesthetic rule set**. The engine does not assume `one genre → one style` or `portrait → one globally fixed placement vocabulary forever`. Instead, multimodal context determines which **Creative Design Systems** are compatible, and seeded, weighted selection resolves a coherent, reproducible **CreativePolicy**.

```text
NORMAL   ───► Rule-Driven   ───► Bottom-Center Default, Middle Safety Escape Only
CREATIVE ───► Policy-Driven ───► Expressive, Context-Aware, Seeded Design Systems
```

---

## 2. Core Architectural & Product Principles

Every component and future upgrade must strictly adhere to these fifteen foundational principles:

1. **Normal is predictable.** Normal mode guarantees dependable, conventional subtitle placement and typography without unexpected visual surprises.
2. **Creative is expressive.** Creative mode crafts visually engaging subtitles tailored to the tone, pacing, and visual composition of the media.
3. **Creativity is policy-driven, not globally hard-coded.** Creative choices belong to modular, self-contained design policies, never to monolithic global aesthetic rules.
4. **Genre is context, not a template ID.** Video genre informs compatibility; it never maps 1:1 to a single rigid visual template.
5. **Emotion is context, not a template ID.** Acoustic and semantic emotion modulates energy and design selection within an approved design system.
6. **Design systems are coherent packages.** Typography, placement, palette, motion, and emphasis must be designed together as a unified visual grammar, never independently randomized.
7. **Variation is controlled, weighted, and seeded.** Multiple valid aesthetics exist for any scene; variation must be deliberate, probabilistic, and reproducible.
8. **LLM/VLM chooses direction, deterministic code executes it.** Multimodal AI interprets high-level context and ranks compatible design policies; deterministic engines handle geometry, typography measurement, and pixel rendering.
9. **Layer 3 owns creative decisions & candidate visual safety.** Creative context, director logic, policy resolution, semantic prominence, policy-level placement selection, and visual candidate safety belong to Layer 3.
10. **Layer 4 owns geometry & containment.** Measuring text, line breaking, wrapping, fitting, bounding box resolution, and deterministic margin containment belong to Layer 4.
11. **Layer 5 owns pixels.** Rasterization, animation frame interpolation, image compositing, and video encoding belong exclusively to Layer 5. Layer 5 never makes placement decisions.
12. **Technical safety is global; aesthetic rules belong to policies.** The platform enforces boundary containment, non-clipping, and valid exports globally; preferred positioning, face-overlap allowance, and visual density belong to individual policies.
13. **Successful experiments must be validated before entering production.** Experimental branches and reference reverse-engineering must pass objective benchmarks before graduating to production policies.
14. **Creative variation must remain reproducible and debuggable.** Given identical media context and an identical seed, the engine must produce identical visual output.
15. **Do not force creative treatment when confidence is low.** When multimodal signals are ambiguous, Creative mode falls back gracefully to `UNIVERSAL_FALLBACK`.

---

## 3. Current Implemented Architecture (Layers 0–5)

The repository has completed its structural refactoring into six decoupled domain layers under `src/`. **The structural layer architecture is complete; no further layer refactoring is permitted.**

Layers 0–5 define modular domain ownership boundaries rather than a rigid numeric sequential execution chain. Runtime pipeline orchestration may interleave Layer 1 (understanding/vision) and Layer 2 (speech/chunking) stages based on pipeline dependency needs, while preserving strict dependency and ownership direction.

```text
Layer 0 — _0_media
Media I/O, container probing, audio demuxing, frame extraction
        │
        ▼
Layer 1 — _1_understanding
Visual understanding, content classification, scene evidence,
faces/persons/products, format/category analysis
        │
        ▼
Layer 2 — _2_speech
ASR (faster-whisper), acoustic alignment (Wav2Vec2), transcript normalization,
phrase chunking, pause/prosody/prominence analysis
        │
        ▼
Layer 3 — _3_creative
Semantic prominence, creative direction, style selection,
typography intent, policy/candidate visual safety, motion intent
        │
        ▼
Layer 4 — _4_layout
Deterministic geometry, text measurement, line breaking,
wrapping, containment, bounding boxes, collision clamping
        │
        ▼
Layer 5 — _5_render
Deterministic rasterization (Pillow), animation execution,
compositing, FFmpeg muxing, export validation
```

### Layer Ownership Boundaries

| Layer | Package Path | Primary Responsibilities | Strict Non-Responsibilities |
|---|---|---|---|
| **Layer 0: Media** | `src/_0_media/` | Probing video containers (`ffmpeg.py`), extracting 16 kHz audio, extracting raw RGB frames. | **Never composites subtitles** (compositing is Layer 5). Never makes styling decisions. |
| **Layer 1: Understanding** | `src/_1_understanding/` | Semantic transcript genre (`semantic_genre.py`), visual CLIP genre (`visual_genre.py`), content profiling (`content_profile.py`), YOLOv11 person/face segmentation, scene-cut detection (`vision.py`), and immutable sparse `OccupancyTrack` detection from sampled luma maps. | **Never decides typography, colors, or placement.** Produces visual evidence only. |
| **Layer 2: Speech** | `src/_2_speech/` | Local ASR (`transcription.py`), acoustic word alignment (`alignment.py`), token normalization (`transcript_normalizer.py`), phrase chunking (`caption_chunker_v2.py`), prosodic pitch/energy/pause analysis (`prosody.py`, `prominence.py`). | **Never decides visual styling or font sizing.** Produces speech timing and prominence evidence only. |
| **Layer 3: Creative** | `src/_3_creative/` | Semantic phrase prominence (`semantics/phrase_prominence.py`), style profiles & presets (`style/`), placement policies (`placement/placement_policy.py`), policy-level & candidate visual safety (interpreting visual evidence, scoring candidate zones, selecting anchors within policy vocabulary), curated font profiles (`typography/`), motion intent (`motion/`). | **Never calculates pixel coordinates or draws frames.** Emits intent and policy only. |
| **Layer 4: Layout** | `src/_4_layout/` | Deterministic geometry: text measurement with HarfBuzz/FreeType (`text_measurement.py`), balanced line breaking (`line_breaking.py`), wrapping, containment, fitting, bounding box calculations, collision margins, and hard clamping (`geometry.py`, `constraints.py`, `layout.py`). | **Never chooses artistic direction or colors.** Translates Layer 3 intent into exact pixel geometry. |
| **Layer 5: Render** | `src/_5_render/` | State rasterization (`renderer.py`), animation interpolation, visual compositing (`compositor.py`), FFmpeg video encoding, post-export validation (`export.py`). | **Never makes placement decisions.** Draws exactly what Layer 4 specified. |

---

## 4. Current Implemented Capabilities [IMPLEMENTED]

The following capabilities are currently implemented and verified in the codebase:

### 4.1. Semantic Phrase Prominence [IMPLEMENTED]

Layer 3 natively supports phrase-level semantic emphasis using multi-token spans rather than isolated words.

* **Authoritative Data Contract**: `CaptionPlan.primary_span: tuple[int, ...]` and `CaptionPlan.keyword_spans: tuple[tuple[int, ...], ...]`.
* **Canonical Flow**:
  ```text
  Caption Analysis
      ↓
  Semantic Role Annotation (BASE, EDITORIAL, EMOTIONAL, TECHNICAL, NUMERIC, IMPACT)
      ↓
  Acoustic Prominence Signals (Pitch F0, RMS Energy, Duration, Pauses)
      ↓
  Phrase Prominence Resolver (phrase_prominence.py)
      ↓
  Final CaptionPlan (primary_span, keyword_spans)
  ```
* **Examples**: Multi-word units such as `"14,000 tons"`, `"social anxiety"`, `"RTX 5090"`, and `"George Clooney"` are captured and styled as single cohesive semantic moments.
* **Compatibility Projections**: Legacy fields `v3_hero_index` (mapped to `primary_span[0]`) and `keyword_indices` (flattened from `keyword_spans`) remain active for backwards compatibility with legacy layout paths.

### 4.2. Visual Placement Evidence & Production Hardening [IMPLEMENTED]

Layer 1 provides computer vision evidence (YOLO segmentation, YuNet face detection) consumed by Layer 3.

* **Architectural Rule**:
  ```text
  Layer 1 produces trustworthy visual evidence.
  Layer 3 interprets that evidence creatively.
  Layer 4 resolves exact geometry.
  Layer 5 never makes placement decisions.
  ```
* **Production Hardening (Relative Fallback Eligibility)**: A production defect where disconnected lower-body person segmentation components (e.g., arms, knees, laps) generated synthetic head evidence in `src/_1_understanding/vision.py` was resolved using two relative fallback eligibility rules:
  1. *Real face dominance / proximity*: If a verified face exists in the same vertical column above the component, the component is treated as a torso/lap and disqualified from generating fallback head coordinates.
  2. *Topmost substantial component*: If another substantial person component exists above the candidate component with significant horizontal overlap, the lower component is disqualified.

### 4.3. User Subtitle Modes [IMPLEMENTED]

The engine exposes two explicit modes via `SubtitleMode` (`src/_3_creative/style/style_profiles.py`):

#### NORMAL Mode
* **Identity**: Uses the dedicated `NORMAL_SUBTITLE` preset.
* **Placement**: Defaults to `bottom-center-safe`. Smart/creative placement and side anchors are disabled. High-confidence `FORBIDDEN` occupancy may trigger the sole safety escape to `middle-center-safe`; if both are forbidden, deterministic least-bad selection is marked degraded.
* **Typography**: Clean, readable sans-serif body text (`Inter Regular/Medium`).
* **Creative Suppression**: `editorial_word_limit = 0`. Semantic prominence roles (`PRIMARY`, `KEYWORD`) are completely suppressed; all words render uniformly in body style.
* **Stability**: Minimal motion, zero translation, standard high-readability drop shadow.
* **Status**: Its exact final font family and shadow depth are intentionally not permanently locked, but its operational contract is fully enforced.

#### CREATIVE Mode
* **Identity**: Dynamically selects category-aware presets (e.g., `tech-premium`, `cinematic-minimal`, `social-punch`, `podcast-short-editorial`).
* **Capabilities**: Word-level reveals, scale/glow accents, phrase prominence styling, speaker-adjacent side placement (landscape), and optional foreground occlusion.
* **Current Orientation Constraint**: In portrait orientation (`height > width`), production currently restricts active candidate anchors to:
  ```python
  PORTRAIT_CANDIDATE_ANCHORS = (BOTTOM_CENTER_SAFE, MIDDLE_CENTER_SAFE)
  ```
  Side anchors (`lower-left`, `lower-right`) are hard-filtered out in portrait videos to guarantee legibility and prevent subject crowding.

### 4.4. Universal Fallback [IMPLEMENTED]

When Creative mode is active but classification confidence is low (`< 0.60`), the category is unknown, or style resolution fails, the engine falls back to `UNIVERSAL_FALLBACK` (`caption_style_preset = "universal-fallback"`).

> [!IMPORTANT]
> **`UNIVERSAL_FALLBACK != NORMAL MODE`**  
> They solve completely different problems:
> * `NORMAL` mode is an **intentional user choice** for conventional, non-creative subtitles.
> * `UNIVERSAL_FALLBACK` is an **internal safety net** within Creative mode when creative confidence is insufficient.

---

## 5. Canonical Target Architecture [TARGET ARCHITECTURE]

The target architecture decouples content classification from visual execution by introducing a **Policy-Driven Creative Director** and a library of **Creative Design Systems**.

### 5.1. Target System Flow Diagram

```mermaid
flowchart TD
    User([USER]) --> ModeChoice{Subtitle Mode}

    %% NORMAL MODE
    ModeChoice -->|NORMAL| NormalPipeline[Normal Mode Engine]
    NormalPipeline --> NormalPolicy[Deterministic Safe Policy]
    NormalPolicy --> NormalGeom[Bottom-Center Default / Middle Safety Escape]
    NormalGeom --> L4_Normal[Layer 4 Layout]
    L4_Normal --> L5_Normal[Layer 5 Render]

    %% CREATIVE MODE
    ModeChoice -->|CREATIVE| CreativeContextNode[Creative Context Aggregation]

    subgraph CreativeContextAggregation [Creative Context Inputs]
        CC_Genre[Genre & Format]
        CC_Emotion[Emotion & Tone]
        CC_Pace[Pace & Prosody]
        CC_Transcript[Transcript & Semantics]
        CC_Visual[Visual Composition & VLM Context]
    end

    CC_Genre --> CreativeContextNode
    CC_Emotion --> CreativeContextNode
    CC_Pace --> CreativeContextNode
    CC_Transcript --> CreativeContextNode
    CC_Visual --> CreativeContextNode

    CreativeContextNode --> CreativeDirector[Creative Director]
    
    subgraph DesignSystemLibrary [Design System Library]
        DS_1[Design System A]
        DS_2[Design System B]
        DS_3[Design System C]
        DS_N[Design System ...]
    end

    DesignSystemLibrary -.->|Registered Grammars| CreativeDirector
    CreativeDirector -->|Rank / Filter| EligibleDS[Eligible Design Systems]
    EligibleDS --> SeedSelector[Weighted / Seeded Selector]
    SeedSelector --> SelectedPolicy[Resolved CreativePolicy]

    subgraph CreativePolicyGrammar [CreativePolicy Contracts]
        CP_Placement[Allowed Placement Grammar]
        CP_Typo[Typography Hierarchy]
        CP_Emphasis[Phrase Emphasis Rules]
        CP_Motion[Motion & Transitions]
        CP_Palette[Palette & Mood]
        CP_Comp[Composition & Density]
    end

    SelectedPolicy --> CreativePolicyGrammar

    CreativePolicyGrammar --> L4_Layout[Layer 4 Layout]
    L4_Layout --> L5_Render[Layer 5 Render]
    L5_Render --> FinalMP4([Final MP4 Output])
    L5_Normal --> FinalMP4
```

---

## 6. Conceptual Taxonomy: Disambiguating Key Concepts

To prevent architectural drift, the following concepts are strictly distinguished:

```text
ContentCategory  ≠  CreativeContext  ≠  DesignSystem  ≠  CreativePolicy
```

### 1. `ContentCategory` (Domain Classification)
* **What it is**: An objective classification of video subject matter (e.g., `PODCAST_INTERVIEW`, `PRODUCT_TECH`, `EDUCATIONAL_TUTORIAL`, `CINEMATIC_STORY`).
* **What it is not**: It is **not** a style definition, **not** a font preset, and **not** a placement rule.
* **Role**: Serves as one input signal among many to the Creative Context.

### 2. `CreativeContext` (Multimodal Evidence State)
* **What it is**: The consolidated factual snapshot of the media, including genre, detected emotion, speech pace, format (short clip vs. long form), speaker structure, transcript semantics, prosody timeline, and visual composition / negative-space maps.
* **What it is not**: Contains no styling instructions, no coordinates, and no font names.

### 3. `DesignSystem` (Aesthetic Grammar Package)
* **What it is**: A self-contained, validated aesthetic grammar (e.g., `Modern Editorial`, `Social Kinetic`, `Documentary Minimal`). It defines how placement, typography, emphasis, motion, and color interact harmoniously.
* **What it is not**: It is not tied to a single genre. One genre (e.g., `PODCAST_INTERVIEW`) can support multiple distinct Design Systems (e.g., `Editorial Serif`, `Modern Magazine`, `Intimate Dialogue`).

### 4. `CreativePolicy` (Concrete Execution Contract)
* **What it is**: The specific, resolved, immutable configuration chosen by the Creative Director for a given video, scene, or segment. It parameterizes Layer 4 geometry and Layer 5 rasterization with exact typography scales, allowed anchor sets, color hex codes, and motion curves.
* **What it is not**: It is not an unconstrained generative script; it is an instance of an approved Design System.

---

## 7. The Design System Architecture

### 7.1. Coherent Packages vs. Uncoordinated Randomization

A central tenet of the target architecture is that **aesthetics must be designed as coherent packages**.

> [!CAUTION]
> **The Anti-Pattern**: Randomly combining independent attributes:
> `random font + random color + random placement + random animation = visual incoherence`

Instead, selection occurs at the **Design System level**. Each Design System defines a complete, internally harmonious grammar:

```text
DesignSystem
├── 1. Placement Grammar       (Allowed regions, side-awareness, negative-space rules)
├── 2. Typography Grammar      (Curated body/hero font pairs, optical ratios, uppercase rules)
├── 3. Semantic Emphasis       (Hero frequency, phrase grouping rules, keyword styling)
├── 4. Animation Grammar       (Entrance curves, settle duration, scale bounds)
├── 5. Palette Grammar         (Base text, accent, background tint, contrast rules)
├── 6. Composition Grammar     (Inline, two-line balanced, stacked hero)
├── 7. Density & Cadence       (Words per caption, presentation duration, silence handling)
├── 8. Transition Behavior     (Cross-caption persistence, cut-handling)
└── 9. Safety Constraints      (Safe zone margins, maximum scale limits)
```

### 7.2. Placement Philosophy Evolution

* **Current Production**: Enforces hard-coded global restrictions (e.g., portrait orientation globally restricts candidates to `BOTTOM_CENTER_SAFE` and `MIDDLE_CENTER_SAFE`).
* **Target Architecture**: Shifts placement vocabulary ownership to `CreativePolicy.allowed_placements`:
  * *Design System A (Editorial)*: Allows `bottom-center` and `middle-center`.
  * *Design System B (Social Punch)*: Allows `center` and `upper-center-safe`.
  * *Design System C (Dialogue Side-Aware)*: Uses speaker-adjacent lateral anchors.
  * *Design System D (Scene-Aware Minimal)*: Dynamically seeks negative visual space.
* **Role of Aspect Ratio**: Aspect ratio remains critical input, but **informs policy eligibility and boundary geometry rather than globally dictating a single creative placement vocabulary**.
* **Invariant**: NORMAL mode uses `bottom-center-safe` by default. Only a high-confidence `FORBIDDEN` occupancy collision may move it to `middle-center-safe`; upper/top and creative side anchors remain prohibited.

### 7.3. Global Technical Safety vs. Policy-Owned Aesthetics

| Dimension | Global Technical Safety (Engine Invariants) | Creative Aesthetic Rules (Policy-Owned) |
|---|---|---|
| **Boundary** | Text must remain strictly inside the renderable video frame. | Preferred vertical placement (lower vs. center vs. upper). |
| **Geometry** | No negative dimensions, zero division, or invalid bounding boxes. | Text box margin widths, line spacing, and padding. |
| **Readability** | Prevent catastrophic unreadability (e.g., white text on white plate without shadow/outline). | Font family pairings, serif vs. sans, uppercase styling. |
| **Integrity** | Video exports must encode valid MP4 containers with audio preserved. | Motion curve dynamics, settle bounce, fade timings. |
| **Platform** | Enforce platform-specific non-interactive UI safe zones where configured. | Word-level prominence frequency and color accent intensity. |
| **Faces** | Prevent accidental occlusion caused by layout miscalculation. | Intentional, stylized torso or negative-space text placement. |

---

## 8. Role of Multimodal AI (LLM / VLM)

Multimodal models provide high-level contextual reasoning. **They must never become responsible for low-level rendering execution.**

```text
ALLOWED:
LLM / VLM
  → Understand scene context & narrative tone
  → Infer creative energy, pace, and mood
  → Rank and filter compatible Design Systems from the registered library

STRICTLY FORBIDDEN:
LLM / VLM
  ❌ Invent arbitrary X / Y pixel coordinates
  ❌ Invent unregistered font names or download external fonts
  ❌ Hallucinate arbitrary RGB color values
  ❌ Emit per-frame rasterization instructions
```

### Future Structured Output Schema

The LLM/VLM Creative Director will emit validated structured JSON conforming to:

```json
{
  "$schema": "https://magichour.ai/schemas/creative_direction_v1.json",
  "design_family": "modern_editorial",
  "variant": "intimate_dialogue",
  "energy": "restrained",
  "placement_strategy": "speaker_aware",
  "hero_density": "low",
  "motion_intensity": "soft",
  "palette_mood": "warm_neutral",
  "confidence": 0.88,
  "rationale": "Reflective personal interview; subdued typography maintains emotional intimacy without visual distraction."
}
```

This structured output maps directly to an existing, validated `DesignSystem` in the library. If validation fails or confidence is below threshold, the deterministic engine reverts to `UNIVERSAL_FALLBACK`.

---

## 9. Controlled Variation, Seeded Determinism & Consistency

### 9.1. Weighted, Seeded Selection

To prevent repetitive, robotic outputs across videos of the same genre, compatible Design Systems are selected probabilistically using a **seeded pseudo-random selector**:

```text
Creative Context (Genre + Tone + Pace + Composition)
        ↓
Compatible Design Systems & Weighting:
    - Editorial Serif      (Weight: 0.35)
    - Documentary Minimal  (Weight: 0.25)
    - Soft Script          (Weight: 0.20)
    - Modern Magazine      (Weight: 0.20)
        ↓
PRNG(Seed + Video_Fingerprint)
        ↓
Resolved CreativePolicy
```

### 9.2. Seeded Determinism for Debugging & UX

* **Reproducibility**: `Same Video + Same Seed → Exact Same Creative Execution`.
* **User Controls**: Enables non-destructive user features in the Web Studio:
  * `Regenerate Style`: Increments style seed, keeping placement and timing intact.
  * `Regenerate Placement`: Re-evaluates spatial alternatives within the selected policy.
  * `Regenerate Motion`: Cycles animation curves within the policy grammar.

### 9.3. Scene-Level Consistency

Styles must not jump erratically from caption to caption. Visual identity is scoped hierarchically:

```text
Video Scope      ──► Base Design System Family (e.g., Modern Editorial)
  │
  ├── Scene 1    ──► Base Variant (e.g., Center-lower dialogue)
  ├── Scene 2    ──► Compatible Variant (e.g., Side-aware interview cut)
  └── Peak Moment──► Controlled Dramatic Accent (e.g., Isolated hero statement)
```

---

## 10. Reverse-Engineered Reference Styles

Building the Design System Library requires reverse engineering high-performing reference videos. Documentation and tooling must capture **behavioral grammar**, not merely static surface appearance.

```text
DO NOT CAPTURE MERELY:
  - Font name
  - Hex color
  - Static X/Y position

MUST CAPTURE THE BEHAVIORAL GRAMMAR:
  - WHEN does placement change relative to camera cuts or subject movement?
  - WHEN does emphasis trigger relative to speech prosody and volume peaks?
  - HOW many words are revealed per glance?
  - HOW do phrases accumulate before clearing the frame?
  - HOW does typography react to emotional shifts in dialogue?
  - HOW long does a visual treatment persist before rhythmically refreshing?
  - HOW does the editor intentionally break repetition to sustain viewer engagement?
```

---

## 11. Initial Design-System Families (Illustrative)

These families serve as exploration archetypes for the library construction phase:

1. **Clean Editorial**: Restrained typography, editorial serif/script accents, muted warm palettes, high stability.
2. **Podcast Dynamic**: Speaker-adjacent side geometry, conversational cadence, subtle phrase reveals.
3. **Social Kinetic**: High-energy punchy sans, selective high-contrast fills, rapid word reveal, active scale accents.
4. **Cinematic Minimal**: Letterboxed proportions, elegant spacing, subtle opacity fades, generous negative space.
5. **Tech / Product**: Clean geometric grotesk typography, precision accents, cool neutral palettes, technical term grouping.
6. **High-Energy Entertainment**: Dynamic bouncy animations, bold display type, expressive color pops.
7. **Documentary**: Grounded, authoritative sans/serif balance, lower-third informational stability.
8. **Playful / Meme**: Irreverent cadence, expressive scale shifts, animated sticker accents.

---

## 12. Current vs. Target Capability Matrix

| Capability Area | Feature / Mechanism | Current Status | Target Architecture | Implementation Milestone |
|---|---|---|---|---|
| **Subsystem Architecture** | Modular Ownership Layers 0–5 | **IMPLEMENTED** | Preserve structural layer stability permanently. | Complete |
| **Subtitle Modes** | `NORMAL` vs `CREATIVE` mode separation | **IMPLEMENTED** | Retain strict mode isolation; allow Normal typography to refine. | Complete |
| **Normal Subtitles** | `NORMAL_SUBTITLE` preset, bottom-center safe | **IMPLEMENTED** | Finalize standard production font family & shadow treatment. | Phase 1 |
| **Semantic Prominence** | `primary_span`, `keyword_spans` multi-word | **IMPLEMENTED** | Authoritative semantic phrase grounding across all policies. | Complete |
| **Placement Safety** | Layer 3 visual safety + Layer 4 geometry | **IMPLEMENTED** | Preserve Layer 3 candidate scoring and Layer 4 containment. | Complete |
| **Portrait Placement** | Hard-coded `PORTRAIT_CANDIDATE_ANCHORS` | **IMPLEMENTED** | Migrate to `CreativePolicy.allowed_placements` per design system. | Phase 2 |
| **Visual Evidence** | Relative fallback eligibility (Rules 1 & 2) | **IMPLEMENTED** | Continue Layer 1 evidence refinement (YOLOv11/YuNet). | Complete |
| **Fallback Routing** | `UNIVERSAL_FALLBACK` preset | **IMPLEMENTED** | Formalize low-confidence routing from Creative Director. | Phase 3 |
| **Design System Library** | Modular aesthetic grammar packages | **PARTIALLY IMPLEMENTED** | Comprehensive library covering 8+ reverse-engineered families. | Phase 1 |
| **Variation Engine** | Controlled weighted seeded selection | **FUTURE WORK** | Seeded selector driving reproducible creative variance. | Phase 3 |
| **Creative Director** | LLM/VLM high-level policy ranking | **FUTURE WORK** | Structured JSON direction ranking; deterministic execution. | Phase 4 |
| **Scene Consistency** | Hierarchical video/scene policy scoping | **FUTURE WORK** | Video-level base family with scene-level variant modulation. | Phase 5 |

---

## 13. Incremental Migration Roadmap

To prevent regressions and avoid risky monolithic rewrites, the target architecture will be phased incrementally:

```text
Phase 1: Deterministic Design Systems ──► Phase 2: Policy Placement Migration
                  │
                  ▼
Phase 3: Seeded Policy Selection      ──► Phase 4: LLM/VLM Creative Director
                  │
                  ▼
Phase 5: Scene-Level Consistency
```

### Phase 1: Build & Validate Deterministic Design Systems
* Reverse engineer reference media to specify behavioral grammars for initial families (`clean-editorial`, `podcast-dynamic`, `tech-premium`).
* Codify each family as a validated `DesignSystem` class defining typography, motion, palettes, and emphasis rules.
* **Acceptance Gate**: All design systems execute 100% deterministically through existing Layers 4 and 5 with zero visual regressions.

### Phase 2: Migrate Placement Architecture
* Decouple the hard-coded `PORTRAIT_CANDIDATE_ANCHORS` from `PlacementPolicyEngine`.
* Introduce `CreativePolicy.allowed_placements`, allowing individual design systems to declare their valid spatial vocabularies while Layer 4 enforces hard boundary safety.
* **Acceptance Gate**: Portrait videos safely access policy-approved creative anchors without covering faces or violating margins.

### Phase 3: Seeded Policy Selector & Creative Context
* Implement `CreativeContext` aggregation compiling genre, pace, emotion, and format.
* Implement weighted, seeded selection resolving `CreativeContext → CreativePolicy`.
* Add seed parameters to CLI and Web Studio to enable `Regenerate Style` workflows.
* **Acceptance Gate**: Verified determinism (`same seed == identical render`; `different seed == distinct valid aesthetic`).

### Phase 4: Multimodal LLM/VLM Creative Director
* Introduce opt-in LLM/VLM direction layer to evaluate `CreativeContext` and rank compatible Design Systems.
* Enforce strict JSON schema validation mapping model responses into the approved library.
* **Acceptance Gate**: Model failure, network absence, or low confidence seamlessly falls back to `UNIVERSAL_FALLBACK` with zero pipeline interruption.

### Phase 5: Scene-Level Consistency & Pacing
* Implement hierarchical policy resolution: base identity per video, modulated variants across scene cuts, and temporary emphasis during emotional speech peaks.
* **Acceptance Gate**: Multi-scene videos maintain unified visual branding across cuts without repetitive visual fatigue.
