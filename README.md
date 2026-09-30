# Magic Hour Dynamic Subtitles

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Tests: Passing](https://img.shields.io/badge/tests-1725%2B%20passed-brightgreen.svg)](tests/)
[![Architecture: V3 Profile--Driven](https://img.shields.io/badge/pipeline-V3%20Dynamic-purple.svg)](PRODUCTION_ARCHITECTURE_PLAN.md)
[![Zero API Keys](https://img.shields.io/badge/offline-100%25%20local-success.svg)](#features)

Local, content-aware, production-grade subtitle generation for video. Magic Hour automatically analyzes video & audio, transcribes speech with word-level acoustic alignment, applies bounded per-genre creative styling, protects faces and critical visual regions, and renders broadcast-quality MP4s with original audio preserved.

**Placement architecture:** [Scene-aware spatiotemporal placement architecture and migration status](docs/SPATIOTEMPORAL_PLACEMENT_ARCHITECTURE.md). Stages A–E are complete and implemented; Stage F controlled opt-in pipeline integration is implemented with validation in progress. Production default remains `placement_engine="legacy"`, with `placement_engine="spatiotemporal"` available as an explicit opt-in evaluation and migration route.

**100% private and offline:** runs entirely on your local machine with zero external API keys or cloud dependencies.

> **Production CLI:** `python -m src input.mp4 -o output.mp4 --style v3 --dynamic-captions`  
> **Interactive Web Studio:** `python scripts/run_web.py` (opens on `http://127.0.0.1:8000`)

---

## Visual Showcase & Architecture

### System Architecture Pipeline
Magic Hour operates on a modular, decoupled architecture where multimodal models understand and rank, while deterministic code and bounded policies own the final visual result.

![System Architecture Overview](docs/assets/architecture_overview.png)

### 1. Typography & Curated Font Profiles
Bundled Google Fonts paired into dedicated category-tuned profiles. Every genre—from creator social clips to cinematic stories—receives typography tailored to its tone.

![Typography Profiles Showcase](docs/assets/typography-profiles-showcase.jpg)

### 2. V3 Dynamic Captions & Semantic Word Reveals
Subtitles feature synchronized progressive word reveals, bounded scale/glow accents, and acoustic speech prominence highlighting that keeps viewers engaged without visual clutter.

![V3 Caption Review Beside Reference](docs/assets/phase-02-v3.png)

### 3. Content-Aware Creative Style Intelligence
Automatic profile matching dynamically coordinates typography hierarchy, emotional accents, and tone-matched emphasis based on lexical, acoustic, and visual scene cues.

![Creative Style Intelligence Contact Sheet](docs/assets/creative-style-contact-sheet.png)

### 4. Bounded Micro-Composition & Emphasis
Dual-layer typography styling elevates punchy terms and technical specifications while strictly honoring safe rendering bounds.

![Style Composer Review](docs/assets/style-composer-emphasis.png)

### 5. Speaker-Adjacent & Cut-Aware Safe Placement
Sampled YOLO segmentation identifies subjects, speakers, and background clutter. Captions automatically lock into safe regions, never cover speaker faces, and maintain spatial continuity across camera cuts.

![Placement Stability Review](docs/assets/phase-03-placement.jpg)

### 6. Benchmark-Driven Quality Validation
Tested against industry baselines across diverse lighting conditions, aspect ratios, speech rates, and speaker layouts.

![Baseline & Comparison Review](docs/assets/phase-01-baseline.jpg)

---

## Features

- 🎙️ **Local Speech Transcription**: Word-level timestamps using `faster-whisper` with optional supplied-transcript alignment and acoustic forced alignment.
- 🎵 **Acoustic Prominence & Prosody**: Word-level scoring combining pitch ($F_0$), RMS energy, pauses, and speech rates to naturally highlight spoken emphasis ($\le 45\%$ of captions).
- 🧠 **Multi-Axis Content Profiling**: Analyzes format, tone, pace, camera mode, and visual density independently rather than forcing a single genre tag.
- 🎨 **Per-Genre Style Policies**: Modular design policies (`podcast`, `product_tech`, `educational`, `story`, `entertainment`, `sports`, `cinematic`) providing curated typography, palettes, and motion rules.
- 🎬 **Deterministic Motion Intelligence & Sequence Coherence**: Inter-caption cadence classification (`rapid_continuation`, `normal_cadence`, `reset_boundary`, `scene_cut_reset`), bounded non-compounding temporal modulation ([0.94, 1.06]), and immutable Layer 3 plan resolution without Layer 4 semantic recomputation.
- 🛡️ **Vision-Aware Safe Placement**: Computer vision (YOLO segmentation, clutter detection, motion analysis) protects speaker faces and upper-body regions.
- 💾 **Persistent Vision Replay**: Content-addressed Layer 1 caching reuses complete `FrameAnalysis` evidence across processes without rerunning video decode or visual inference; corrupt or incompatible entries safely recompute.
- ✂️ **Scene Cut Stability**: Captions maintain placement across cuts during continuous speech; silent post-speech holds are cleanly trimmed at cut boundaries.
- 🌐 **Interactive Web Studio**: Built-in local browser studio with live progress tracking, HTTP Range video streaming, and non-destructive preview controls.
- ⚡ **Zero Cloud Dependencies**: Runs completely locally on CPU or CUDA GPU.

---

## Quick Start

### Installation

Requires **Python 3.10+**. FFmpeg is resolved automatically through Python environment dependencies.

```bash
# Clone repository
git clone https://github.com/rahulsiiitm/magic-hour-subtitles.git
cd magic-hour-subtitles

# Install in editable mode
python -m pip install -e .
```

### 1. Interactive Web Studio (Recommended)

Launch the high-performance local web studio:

```bash
python scripts/run_web.py
```

Open `http://127.0.0.1:8000` in your browser to upload videos, select sample clips, configure presets, and view live processing logs.

### 2. Command Line Usage

Render dynamic captions with the production V3 engine:

```bash
python -m src input.mp4 -o output.mp4 \
  --style v3 \
  --dynamic-captions \
  --caption-diagnostics
```

### Auto-Classification (Hybrid Lexical + Visual)

Automatically determine video profile and route to the optimal per-genre styling policy:

```bash
python -m src input.mp4 -o output.mp4 \
  --style v3 \
  --dynamic-captions \
  --auto-classify-content \
  --caption-diagnostics
```

### Useful Options & Flags

| Flag | Description |
| --- | --- |
| `--subtitle-mode <mode>` | Selects subtitle mode: `creative` (full dynamic engine) or `normal` (safe, conventional, bottom-center by default with a middle-center occupancy safety escape). |
| `--style v3` | Selects the modern V3 rendering and styling engine (default recommended). |
| `--dynamic-captions` | Enables dynamic progressive word reveals and animated caption states. |
| `--phrase-aware-chunking` | Activates global phrase-aware chunking for natural linguistic pauses. |
| `--smart-placement` | Uses computer vision to calculate clutter-free, face-safe anchor coordinates. |
| `--behind-subject` | Composites text behind foreground subjects when readability permits. |
| `--auto-classify-content` | Classifies video content and selects category-specific styling policy. |
| `--content-format <fmt>` | Manually overrides format (`podcast-interview`, `product-demo`, `educational-tutorial`, etc.). |
| `--content-category <cat>` | Manually overrides category (`podcast-interview`, `product-tech`, etc.). |
| `--podcast-format <fmt>` | Sets podcast geometry: `short-clip` (<= 60s) or `long-form` (> 60s side-placement). |
| `--placement-engine <engine>` | Placement engine: `legacy` (production default) or `spatiotemporal` (opt-in candidate generation, scoring, and temporal trajectory optimization). |
| `--caption-style-preset <name>`| Selects an explicit creative preset (e.g. `creator-social`, `cinematic-serif`, `tech-premium`). |
| `--export-srt` | Exports an `.srt` subtitle file alongside the rendered MP4. |
| `--caption-diagnostics` | Emits detailed timing, placement, and classification JSON logs. |

Explore all parameters with:
```bash
python -m src --help
```

---

## Subsystem Architecture

The codebase is organized into six decoupled domain layers defining modular ownership boundaries rather than a rigid numeric execution chain (runtime orchestration interleaves Layer 1 understanding and Layer 2 speech stages as needed):

```text
src/
├── _0_media/          # Layer 0: Media I/O (FFmpeg probing, 16 kHz audio demuxing, frame sampling)
├── _1_understanding/  # Layer 1: Multimodal Understanding (semantic genre, CLIP visual genre, vision evidence)
├── _2_speech/         # Layer 2: Speech Pipeline (faster-whisper, acoustic alignment, phrase chunking, prosody)
├── _3_creative/       # Layer 3: Creative Direction (phrase prominence, style profiles, presets, placement policies)
├── _4_layout/         # Layer 4: Deterministic Layout (text measurement, line breaking, bounding boxes, safe margins)
├── _5_render/         # Layer 5: Rasterization & Compositing (Pillow renderer, animation, compositing, FFmpeg export)
├── core/              # Core data models, pipeline configuration, and diagnostic schemas
└── pipeline.py        # Top-level pipeline orchestrator
```

### Module Responsibilities

| Subsystem | Core Modules | Primary Responsibility |
| --- | --- | --- |
| **Media I/O (L0)** | `src/_0_media/` | Container probing, 16 kHz audio demuxing, frame sampling. Never composites video. |
| **Understanding (L1)** | `src/_1_understanding/` | Content classification, content-addressed `FrameAnalysis` replay, YOLO/YuNet vision evidence, and immutable sparse `OccupancyTrack` detection from the existing sampled `gray_map`. |
| **Speech (L2)** | `src/_2_speech/` | faster-whisper transcription, Wav2Vec2 acoustic alignment, normalizer, and phrase-aware chunker. |
| **Creative (L3)** | `src/_3_creative/` | Semantic phrase prominence (`primary_span`), style profiles, category presets, placement policies, and visual candidate safety. |
| **Layout (L4)** | `src/_4_layout/` | Deterministic typography measurement, line breaking, wrapping, bounding box containment, collision clamping. |
| **Render (L5)** | `src/_5_render/` | State rasterization, animation execution, video compositing, FFmpeg multiplexing, export validation. |
| **Studio & CLI** | `web/server.py`, `cli.py`, `scripts/run_web.py` | Browser studio, REST APIs, CLI parsing, and developer diagnostics. |

---

## Safety & Placement Invariants

Magic Hour enforces strict invariant safety rules across all production rendering:

1. **NORMAL vs. CREATIVE Isolation**: Normal mode uses deterministic, conventional `bottom-center-safe` placement and body-only styling. Its only automatic placement exception is a safety escape to `middle-center-safe` when high-confidence `FORBIDDEN` occupancy makes the default illegal; this never enables creative routing or side placement.
2. **No Top Placements**: Normal production candidate generation excludes all top/upper anchors. Manual top requests resolve to `bottom-center-safe`.
3. **Anchor Stability**: A continuously visible caption block keeps a single base anchor for its entire duration. Word animations alter opacity, scale, and reveals—never base spatial placement.
4. **Cut-Aware Hold Trimming**: Continuous speech flows across camera cuts; only silent post-speech holds are trimmed at cut boundaries to prevent jarring jumps.
5. **Subject Safety First**: Safe placement precedes occlusion compositing. Text is never shifted into illegible regions or placed over speaker faces.
6. **Deterministic Precedence**: Explicit user flags (`--subtitle-mode`, `--caption-style-preset`, `--content-category`) always take strict precedence over automated heuristics.
7. **Transactional MP4 Promotion**: Renders stage to temporary files and atomically promote only upon verification; interrupted jobs never leave corrupt outputs.

---

## Testing & Benchmarks

The regression test suite contains **1,725+ automated test cases** covering deterministic chunking, safe placement, typography metrics, motion sequence coherence, and end-to-end pipeline execution.

```powershell
# Run all unit tests
pytest -q

# Benchmark verification
python scripts/check_benchmark_environment.py
python scripts/evaluate_production_profiles.py
python scripts/evaluate_benchmarks.py --video-id asus_product_tech
```

### Cross-product caption comparison

Place each source and its available rendered outputs in a case directory. Output
filenames are used as labels, so the number of products is unrestricted and
missing products require no placeholder files.

```text
benchmark_inputs/
  breaking_habits/
    source.mp4
    magic_hour.mp4
    veed.mp4
    opusclip.mp4
```

```powershell
python scripts/create_caption_comparison.py `
  --input-dir benchmark_inputs `
  --output-dir benchmark_outputs `
  --frames 10
```

Use `--timestamps 4.2 8.75 14.4` for exact source timestamps, or pass
`--config benchmark_config.json` with per-case timestamp lists. The command
writes `alignment_report.json`, `benchmark_manifest.json`, a static
`benchmark_report.html`, full-resolution comparisons, and readable paginated
contact sheets. When files are named `magic_hour.mp4`, `veed.mp4`,
`opusclip.mp4`, and `submagic.mp4`, it also produces a fixed 2x2 competitor
grid; missing files appear as `NOT PROVIDED` and are never inferred from image
content. Source videos and rendered outputs are read-only.

Proposal-specific factual observations can be attached without affecting frame
selection or rendering:

```json
{
  "breaking_habits": {
    "timestamps": [4.2],
    "observations": {
      "4.2": ["Source text occupies the lower center."]
    }
  }
}
```

---

## Detailed Documentation

- [System Architecture](docs/SYSTEM_ARCHITECTURE.md) — Implemented 6-layer architecture, runtime flow, and subsystem contracts.
- [Canonical Creative Engine Architecture](docs/CREATIVE_ENGINE_ARCHITECTURE.md) — Target creative director, design system library, seeded determinism, and migration roadmap.
- [Codebase Audit Report](CODEBASE_AUDIT.md) — Current state, risk register, and verified test metrics.
- [Font Library & Typography Guide](docs/FONT_LIBRARY.md) — Bundled 292 fonts, pairings, and licensing metadata.
- [Interactive Colab Demo](notebooks/Magic_Hour_Dynamic_Subtitles_Demo.ipynb) — Cloud demonstration notebook.

---

## License

This project is licensed under the [MIT License](LICENSE).
