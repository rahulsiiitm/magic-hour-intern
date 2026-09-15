# Magic Hour Dynamic Subtitles

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Tests: Passing](https://img.shields.io/badge/tests-1169%2B%20passed-brightgreen.svg)](tests/)
[![Architecture: V3 Profile--Driven](https://img.shields.io/badge/pipeline-V3%20Dynamic-purple.svg)](PRODUCTION_ARCHITECTURE_PLAN.md)
[![Zero API Keys](https://img.shields.io/badge/offline-100%25%20local-success.svg)](#features)

Local, content-aware, production-grade subtitle generation for video. Magic Hour automatically analyzes video & audio, transcribes speech with word-level acoustic alignment, applies bounded per-genre creative styling, protects faces and critical visual regions, and renders broadcast-quality MP4s with original audio preserved.

**100% private and offline:** runs entirely on your local machine with zero external API keys or cloud dependencies.

> **Production CLI:** `python -m src input.mp4 -o output.mp4 --style v3 --dynamic-captions`  
> **Interactive Web Studio:** `python scripts/run_web.py` (opens on `http://127.0.0.1:8000`)

---

## Visual Showcase & Architecture

### System Architecture Pipeline
Magic Hour operates on a layered, unidirectional creative pipeline where multimodal models understand and rank, while deterministic code and bounded per-genre policies own the final visual result.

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
- 🛡️ **Vision-Aware Safe Placement**: Computer vision (YOLO segmentation, clutter detection, motion analysis) protects speaker faces and upper-body regions.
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
| `--style v3` | Selects the modern V3 rendering and styling engine (default recommended). |
| `--dynamic-captions` | Enables dynamic progressive word reveals and animated caption states. |
| `--phrase-aware-chunking` | Activates global phrase-aware chunking for natural linguistic pauses. |
| `--smart-placement` | Uses computer vision to calculate clutter-free, face-safe anchor coordinates. |
| `--behind-subject` | Composites text behind foreground subjects when readability permits. |
| `--auto-classify-content` | Classifies video content and selects category-specific styling policy. |
| `--content-format <fmt>` | Manually overrides format (`podcast-interview`, `product-demo`, `educational-tutorial`, etc.). |
| `--content-category <cat>` | Manually overrides category (`podcast-interview`, `product-tech`, etc.). |
| `--podcast-format <fmt>` | Sets podcast geometry: `short-clip` (<= 60s) or `long-form` (> 60s side-placement). |
| `--caption-style-preset <name>`| Selects an explicit creative preset (e.g. `creator-social`, `cinematic-serif`, `tech-premium`). |
| `--export-srt` | Exports an `.srt` subtitle file alongside the rendered MP4. |
| `--caption-diagnostics` | Emits detailed timing, placement, and classification JSON logs. |

Explore all parameters with:
```bash
python -m src --help
```

---

## Subsystem Architecture

```text
src/
├── _0_media/             # Layer 0: Media I/O (FFmpeg wrapper, probing, audio demuxing, compositing)
├── _1_understanding/   # Layer 1: Multimodal Classification (semantic genre, CLIP visual genre, tone)
├── _2_speech/            # Layer 2: Audio Pipeline (transcription, alignment, prosody, word prominence)
├── policies/             # Layer 4: Per-Genre Style Policies (podcast, tech, educational, story, etc.)
├── planning/             # Layer 3 & 5: Creative Planning (plan compiler, placement geometry, occlusion)
├── rendering/            # Layer 6 & 7: Rasterization & Encoding (layout engine, Pillow renderer)
└── pipeline.py           # Top-level pipeline orchestrator
```

### Module Responsibilities

| Subsystem | Core Modules | Primary Responsibility |
| --- | --- | --- |
| **Media I/O (L0)** | `src/_0_media/` | Container probing, 16 kHz audio demuxing, frame sampling, video encoding, and atomic promotion. |
| **Understanding (L1)** | `src/_1_understanding/` | Multimodal classification (`content_profile.py`, `semantic_genre.py`, `visual_genre.py`). |
| **Speech (L2)** | `src/_2_speech/` | Audio demuxing, faster-whisper transcription, acoustic alignment, prosody, and word prominence scoring. |
| **Policies (L4)** | `src/policies/`, `template_registry.py`, `palette_registry.py` | Per-genre design rules, curated font profiles, bounded color palettes, and motion bounds. |
| **Planning (L3/L5)** | `caption_chunker_v2.py`, `placement.py`, `podcast_placement.py`, `occlusion.py` | Phrase chunking, spatial geometry envelope, safe margin enforcement, and plan compilation. |
| **Rendering (L6/L7)** | `layout.py`, `renderer.py`, `typography.py` | State rasterization, progressive reveals, typography glyph validation. |
| **Studio & CLI** | `web/server.py`, `cli.py`, `scripts/run_web.py` | REST APIs, HTTP Range streaming, CLI parameters, and developer diagnostics. |

---

## Safety & Placement Invariants

Magic Hour enforces strict invariant safety rules across all production rendering:

1. **No Top Placements**: Normal production candidate generation excludes all top/upper anchors. Manual top requests resolve to `bottom-center-safe`.
2. **Anchor Stability**: A continuously visible caption block keeps a single base anchor for its entire duration. Word animations alter opacity, scale, and reveals—never base spatial placement.
3. **Cut-Aware Hold Trimming**: Continuous speech flows across camera cuts; only silent post-speech holds are trimmed at cut boundaries to prevent jarring jumps.
4. **Subject Safety First**: Safe placement precedes occlusion compositing. Text is never shifted into illegible regions or placed over speaker faces.
5. **Deterministic Precedence**: Explicit user flags (`--caption-style-preset`, `--content-format`) always take strict precedence over automated classification heuristics.
6. **Transactional MP4 Promotion**: Renders stage to temporary files and atomically promote only upon verification; interrupted jobs never leave corrupt outputs.

---

## Testing & Benchmarks

The regression test suite contains **1,169 automated test cases and 153 subtests** covering deterministic chunking, safe placement, typography metrics, and end-to-end pipeline execution.

```powershell
# Run all unit tests
pytest -q

# Benchmark verification
python scripts/check_benchmark_environment.py
python scripts/evaluate_production_profiles.py
python scripts/evaluate_benchmarks.py --video-id asus_product_tech
```

---

## Detailed Documentation

- [Production Architecture & Implementation Plan](PRODUCTION_ARCHITECTURE_PLAN.md) — Comprehensive design specifications, layer breakdown, and roadmap.
- [Codebase Audit Report](CODEBASE_AUDIT.md) — Current state, risk register, and verified test metrics.
- [Auto-Style Architecture](docs/AUTO_STYLE_ARCHITECTURE.md) — Classification, category, and typography systems.
- [Podcast Placement Evaluation](docs/podcast-placement-v1.md) — Speaker-adjacent and short-clip placement behavior.
- [Font Library & Typography Guide](docs/FONT_LIBRARY.md) — Bundled fonts, pairings, and licensing metadata.
- [Interactive Colab Demo](notebooks/Magic_Hour_Dynamic_Subtitles_Demo.ipynb) — Cloud demonstration notebook.

---

## License

This project is licensed under the [MIT License](LICENSE).
