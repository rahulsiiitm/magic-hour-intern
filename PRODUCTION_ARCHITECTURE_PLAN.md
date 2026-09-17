# Production Creative Caption System — Architecture & Implementation Plan

> [!WARNING]
> **SUPERSEDED / HISTORICAL DESIGN DOCUMENT (15 September 2026)**  
> This plan documented an interim 8-layer design (`src/policies/`, `src/planning/`, `src/rendering/`) that was subsequently refactored into the canonical 6-layer architecture (`_0_media` through `_5_render`).  
> **Authoritative Current Contract:** See [docs/SYSTEM_ARCHITECTURE.md](docs/SYSTEM_ARCHITECTURE.md).  
> **Canonical Target Architecture:** See [docs/CREATIVE_ENGINE_ARCHITECTURE.md](docs/CREATIVE_ENGINE_ARCHITECTURE.md).

**Status:** Superseded / Historical Reference  
**Original Date:** 15 September 2026  
**Scope:** Layered, profile-driven creative captioning pipeline with modular per-genre style policies and deterministic rendering.  
**Core Decision:** Multimodal models analyze and classify; bounded per-genre policies and deterministic compilers own typography, geometry, and final visual pixels.

---

![Magic Hour Pipeline Architecture](docs/assets/architecture_overview.png)

---

## 1. Executive Summary

Magic Hour generates production-grade, content-aware dynamic captions for video. The system strictly avoids unconstrained LLMs that hallucinate arbitrary fonts, coordinates, or animations. Instead, the production architecture implements a **multi-stage, unidirectional, profile-driven pipeline**:

```text
Multimodal Video & Audio Evidence
    │
    ▼
Layer 1: Multimodal Understanding & Profiling (src/_1_understanding/)
    │
    ▼
Layer 2: Speech, Alignment & Prosodic Prominence (src/_2_speech/)
    │
    ▼
Layer 3: Visual & Scene Placement Engine (src/vision.py, placement)
    │
    ▼
Layer 4: Per-Genre Style Policy Layer (src/policies/)
    │
    ▼
Layer 5: Deterministic Creative Plan Compiler (src/planning/)
    │
    ▼
Layer 6: Timeline & Perceptual Validation
    │
    ▼
Layer 7: Fast Interactive Preview & Studio UX (web/server.py)
    │
    ▼
Deterministic Pixel Render & Atomic Promotion (src/rendering/)
```

### Core Product Guarantee
> **Understand the video, select the exact visual language for its genre, and execute it deterministically with zero manual correction required.**

---

## 2. End-to-End System Flow

```mermaid
flowchart TD
    A[Raw Video Upload] --> B[Ingest & Preflight Probe]
    B --> C[Audio Demuxing]
    B --> D[Visual Frame Sampling]
    
    %% Layer 2
    C --> E1[faster-whisper Transcription]
    E1 --> E2[Acoustic Forced Alignment]
    C --> E3[Prosody Pitch & Energy Analysis]
    E2 --> E4[Word-Level Prominence Scorer]
    E3 --> E4
    
    %% Layer 1
    E1 --> F1[Transcript Semantic Genre]
    D --> F2[CLIP Visual Genre & Camera Mode]
    C --> F3[Acoustic Tone & Energy]
    F1 --> F4[ContentStyleProfile Resolver]
    F2 --> F4
    F3 --> F4
    
    %% Layer 3
    D --> G1[YOLO Person & Face Detection]
    D --> G2[Scene Cut & Clutter Detection]
    G1 --> G3[Placement Geometry Engine]
    G2 --> G3
    
    %% Layer 4
    F4 --> H[Per-Genre Style Policy Resolver]
    H --> H1[Genre Policy: Podcast / Tech / Edu / Story]
    H1 --> H2[Curated Template & Palette Selection]
    
    %% Layer 5
    E4 --> I[Deterministic Creative Plan Compiler]
    G3 --> I
    H2 --> I
    I --> J[Immutable creative_plan.json]
    
    %% Layer 6
    J --> K{Timeline & Contrast Validation}
    K -- Violations Found --> L[Deterministic Fallback Ladder]
    L --> K
    K -- Valid --> M[Representative Preview Windows 3-5 clips]
    
    %% Layer 7
    M --> N{Web Studio / User Approval}
    N -- Override Style/Palette/Text --> I
    N -- Accept --> O[V3 Pillow Rasterizer & FFmpeg Remuxer]
    O --> P[Atomic Output Promotion: final.mp4 + final.srt]
```

---

## 3. Detailed Subsystem Layers

```text
src/
├── _0_media/             # Layer 0: Media I/O & Hardware Abstraction (FFmpeg)
│   ├── __init__.py
│   ├── ffmpeg.py         # Probing, audio extraction, frame sampling
│   └── compositor.py     # Stream multiplexing, video encode, atomic promotion
│
├── _1_understanding/   # Layer 1: Multimodal Classification & Profiling
│   ├── content_classification.py
│   ├── content_profile.py
│   ├── semantic_genre.py
│   └── visual_genre.py
│
├── _2_speech/            # Layer 2: Speech, Alignment, Prosody & Prominence
│   ├── transcription.py
│   ├── alignment.py
│   ├── prosody.py
│   └── prominence.py
│
├── policies/             # Layer 4: Per-Genre Style Policies (NEW)
│   ├── models.py         # GenrePolicy, CreativeTemplate, SpeakerPolicy
│   ├── resolver.py       # Profile -> GenrePolicy lookup registry
│   ├── palettes.py       # Bounded palette registry & contrast checkers
│   ├── podcast.py        # Podcast & interview policy
│   ├── product_tech.py   # Tech review & demo policy
│   ├── educational.py    # Tutorials & explainer policy
│   ├── story.py          # Vlog & personal narrative policy
│   ├── entertainment.py  # Social skits & high-energy comedy
│   ├── sports.py         # Sports highlights & fitness action
│   └── cinematic.py      # Cinematic stories & emotional montages
│
├── planning/             # Layer 3 & 5: Creative Compilation & Placement
│   ├── compiler.py       # Pure deterministic CreativePlanCompiler
│   ├── contracts.py      # CreativePlan, SemanticMoment, CreativeCaption
│   ├── placement.py      # Geometry envelope & anchor planner
│   ├── podcast_placement.py # Multi-speaker & adjacent placement
│   └── occlusion.py      # Safe behind-subject compositing
│
├── rendering/            # Layer 7: Pixel Rasterization & Encoding
│   ├── layout.py         # Text measuring, wrapping & bounding boxes
│   ├── renderer.py       # Pillow subtitle state rasterizer
│   ├── compositor.py     # FFmpeg encode & atomic file promotion
│   └── typography.py     # Font loading & glyph validation
│
├── web/                  # Web Studio Interface & Job Orchestration
│   ├── server.py         # REST API & Range video streaming
│   ├── app.js            # Interactive studio logic
│   └── index.html        # Clean modern dark-mode UI
│
└── pipeline.py           # Top-level pipeline orchestrator
```

---

### Layer 1: Multimodal Understanding & Profiling (`src/_1_understanding/`)
**Responsibility:** Analyze video streams without making styling or layout decisions. Describe *what* the video is across independent dimensions.

- **`ContentFormat`**: `podcast-interview`, `talking-head`, `educational-tutorial`, `product-demo`, `story-vlog`, `high-energy-entertainment`, `cinematic-emotional`.
- **`ProfileTone`**: `calm`, `serious`, `reflective`, `vulnerable`, `playful`, `technical`, `dramatic`, `confident`, `motivational`.
- **`SpeakerMode`**: `solo`, `alternating`, `overlap`, `unknown`.
- **`CameraMode`**: `static`, `talking-head`, `screen`, `mixed`, `dynamic`.
- **Modality Separation Rule**:
  - Transcript semantics exclusively own format category.
  - Video visual evidence exclusively owns camera mode and visual density.
  - Audio tone + measured visual character exclusively own palette mood.

---

### Layer 2: Speech, Alignment & Prosodic Prominence (`src/_2_speech/`)
**Responsibility:** Extract timing, phonemes, and acoustic cues to identify which words carry spoken importance.

- **Transcription (`transcription.py`)**: `faster-whisper` word timestamps.
- **Alignment (`alignment.py`)**: Acoustic forced alignment for sub-word precision.
- **Prosody (`prosody.py`)**: Computes pitch contours ($F_0$), RMS energy, speaking rate, and local pauses.
- **Prominence Scorer (`prominence.py`)**:
  - Evaluates relative acoustic energy, pitch deviation, vowel duration, and phrase boundary placement.
  - Strips out grammatical stop words ("the", "and", "is", etc.).
  - Selects **at most one** prominent word per caption.
  - Hard limit: $\le 45\%$ of total captions receive prominence to avoid visual fatigue.

---

### Layer 3: Visual & Scene Placement Engine (`src/vision.py`, `src/planning/placement.py`)
**Responsibility:** Calculate spatial boundaries to guarantee caption readability and prevent obstructing video subjects.

- **YOLO Detection**: Locates faces, persons, and primary subjects.
- **Safe Margin Invariant**: Normal candidate generation excludes all top/upper positions. Explicit top requests normalize to `bottom-center-safe`.
- **Segment Spatial Stability**: Continuous caption segments retain one single $(X, Y)$ anchor throughout their duration.
- **Cut-Tail Trimming**: Silent post-speech hold is trimmed at cut boundaries, preventing captions from jarringly hanging across scene cuts.

---

### Layer 4: Per-Genre Style Policy Layer (`src/policies/`)
**Responsibility:** Encapsulate all design rules, font pairings, scales, motion parameters, and layout tolerances for each specific genre into modular, isolated files.

```python
@dataclass(frozen=True)
class GenrePolicy:
    genre_id: str
    compatible_formats: tuple[ContentFormat, ...]
    templates: tuple[CreativeTemplate, ...]
    default_template_id: str
    palette_family_ids: tuple[str, ...]
    placement_policy: PlacementPolicyType
    max_lines: int
    motion_intensity: MotionIntensity
    keyword_emphasis: EmphasisIntensity
    speaker_policy: SpeakerPolicy | None
    fallback_policy_id: str = "clean-editorial"
```

#### Individual Genre Policies:
| Module | Target Genre | Typography Style | Motion / Reveal | Placement Policy |
| --- | --- | --- | --- | --- |
| `podcast.py` | Podcast / Interviews | Clean Sans / Editorial Sans | Restrained word reveal | Bottom-center, speaker-role separation |
| `product_tech.py` | Tech Demos / Reviews | Geometric Tech Sans | Subtle tech glow, spec highlights | Center-safe, protects product UI |
| `educational.py` | Tutorials / Explainers | High-Legibility UI Sans | Keyword-focused, list-aware | Fixed bottom-safe, stable reading flow |
| `story.py` | Vlogs / Narratives | Casual Modern Sans | Soft reveals, emotional pause sync | Face-safe bottom-center |
| `entertainment.py` | Social Entertainment / Skits | Punchy Bold Display | Snappy scale pops, high contrast | Bottom-safe, dynamic punch |
| `sports.py` | Sports / Fitness | Slanted Athletic Display | High-energy pop, hero second-line | Action-safe, high contrast |
| `cinematic.py` | Story Films / Cinematic | Classic Serif / Minimal Sans | Minimalist fade, intentional breath | Unobtrusive bottom-safe margins |

---

### Layer 5: Deterministic Creative Plan Compiler (`src/planning/`)
**Responsibility:** Pure synthesis engine that merges Layers 1–4 into an immutable, versioned plan.

```text
Evidence (L2+L3) + Profile & Policy (L1+L4) + Palette 
    ──▶ [ CreativePlanCompiler ] ──▶ creative_plan.json
```

- **Purity Guarantee**: Pure function. No network calls, no model inference, no disk I/O.
- **Semantic Moments**: Assigns each caption a role (`SUPPORT`, `EMPHASIS`, or `HERO`).
  - At least $70\%$ of captions must remain `SUPPORT`.
  - Consecutive `HERO` moments are strictly prohibited.
- **Byte-Stable Replay**: The same inputs and fingerprint produce identical `creative_plan.json` output across any machine.

---

### Layer 6: Timeline & Perceptual Validation
**Responsibility:** Comprehensive pre-render safety checks.

1. **Static Contract Checks**:
   - 100% timed speech coverage.
   - All glyphs supported by registered font files.
   - Scale factors within $[1.0, 1.35]$ envelope.
2. **Perceptual Timeline Checks**:
   - Zero out-of-bounds or clipped bounding boxes.
   - WCAG-compliant contrast ratio ($\ge 4.5:1$) against sampled video background pixels.
   - Zero within-segment base coordinate jitter.
3. **Fallback Ladder**:
   - Failed contrast $\to$ Add backing pill / dark outline.
   - Oversized text $\to$ Reduce font size by $10\% \to$ Re-wrap lines $\to$ Baseline clean template.

---

### Layer 7: Fast Interactive Preview & Studio UX (`web/server.py`)
**Responsibility:** Deliver rapid feedback in the local browser studio before executing the full encode.

```mermaid
sequenceDiagram
    actor User
    participant Studio as Web Studio UI
    participant Server as web/server.py
    participant Compiler as Plan Compiler
    participant Renderer as V3 Renderer

    User->>Studio: Upload video & choose Auto/Preset
    Studio->>Server: POST /api/generate
    Server->>Server: Run Ingest, Speech L2, Profile L1, Vision L3
    Server->>Compiler: Compile Initial Plan
    Server->>Renderer: Render 3-5 Preview Frames
    Server-->>Studio: Return Preview Frames & Detected Profile
    
    alt User Adjusts Style or Edits Text
        User->>Studio: Change Palette / Template / Edit Transcript
        Studio->>Server: PATCH /api/jobs/{id}/creative-plan
        Server->>Compiler: Recompile Plan (takes < 50ms, skips ASR/Vision)
        Server->>Renderer: Re-render Preview Frames
        Server-->>Studio: Updated Previews
    end

    User->>Studio: Click "Accept & Render"
    Studio->>Server: POST /api/jobs/{id}/render
    Server->>Renderer: Full MP4 Render (Staged)
    Server->>Server: Atomic File Promotion
    Server-->>Studio: Final MP4 + SRT ready
```

#### Preview Window Selection:
The preview generator renders 3 to 5 key moments:
1. **Opening Hook**: First caption of the video.
2. **Typical Support Caption**: Median duration standard dialogue.
3. **Semantic Emphasis Moment**: Top-scoring prominence word.
4. **Speaker Switch**: Point of speaker transition (if multi-speaker).
5. **Complex Visual Scene**: Frame with highest visual clutter or cut.

---

## 4. Visual Showcase & Baseline Comparisons

### Typography & Curated Font Profiles
Bundled Google Fonts paired into dedicated category-tuned profiles ensuring brand-level typography:
![Typography Profiles](docs/assets/typography-profiles-showcase.jpg)

### Dynamic Captions & Semantic Word Reveals
Subtitles feature synchronized word reveals, bounded scale/glow accents, and intelligent semantic hero word emphasis:
![V3 Caption Review](docs/assets/phase-02-v3.png)

### Content-Aware Creative Style Intelligence
Automatic profile matching coordinates typography hierarchy and emotional accents:
![Creative Style Contact Sheet](docs/assets/creative-style-contact-sheet.png)

### Safe Placement & Face Protection
YOLO segmentation identifies subjects and background clutter, keeping captions anchored in safe margins away from faces:
![Placement Stability Review](docs/assets/phase-03-placement.jpg)

---

## 5. Phased Implementation Roadmap

```mermaid
gantt
    title Implementation Phases
    dateFormat  YYYY-MM-DD
    section Completed Foundations
    Multi-Axis Content Profiling (L1)       :done, 2026-09-10, 2026-09-14
    Speech Prominence & Prosody (L2)         :done, 2026-09-12, 2026-09-15
    Transactional MP4 Promotion              :done, 2026-09-14, 2026-09-15
    section Current Priority
    Extract src/policies/ per-genre modules  :active, 2026-09-16, 2026-09-18
    Deterministic Plan Compiler (L5)         :2026-09-18, 2026-09-20
    Representative Preview UX & Web Studio   :2026-09-20, 2026-09-23
    section Production Acceptance
    Frozen 10-Clip Acceptance Benchmark      :2026-09-23, 2026-09-26
    Restore Automated CI/CD Suite            :2026-09-26, 2026-09-28
```

### Phase 1: Modularize `src/policies/`
- Create `src/policies/models.py`, `resolver.py`, `palettes.py`.
- Implement `podcast.py`, `product_tech.py`, `educational.py`, `story.py`, `entertainment.py`, `sports.py`, `cinematic.py`.
- Delegate `template_registry.py` and `style_profiles.py` to `policies/`.
- Ensure all 1,169 regression tests continue to pass.

### Phase 2: Pure Creative Plan Compiler (`src/planning/compiler.py`)
- Formalize `CreativePlan`, `SemanticMoment`, and `CreativeCaption` dataclasses.
- Implement `compile_creative_plan()`.
- Validate byte-stable serialization to `creative_plan.json`.

### Phase 3: Fast Preview Generation & Web Studio
- Implement 3–5 window preview selector.
- Add `/api/jobs/{id}/preview`, `PATCH /api/jobs/{id}/creative-plan`, and `POST /api/jobs/{id}/render` to `web/server.py`.
- Connect non-destructive style switching to the Web Studio UI.

### Phase 4: Production Release Gates & CI
- Create frozen 10-clip real-media acceptance set in `benchmarks/production_profiles/`.
- Reinstate GitHub Actions workflow for automated test runs.
- Run blind comparative review (Baseline V3 vs. Profile-Driven System vs. VEED).
