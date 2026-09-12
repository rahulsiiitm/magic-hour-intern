# Magic Hour Dynamic Subtitles

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Tests: Passing](https://img.shields.io/badge/tests-690%2B%20passed-brightgreen.svg)](tests/)
[![Architecture: V3](https://img.shields.io/badge/pipeline-V3%20Dynamic-purple.svg)](docs/SYSTEM_ARCHITECTURE.md)
[![Zero API Keys](https://img.shields.io/badge/offline-100%25%20local-success.svg)](#features)

Local, content-aware, production-grade subtitle generation for video. Magic Hour automatically transcribes speech, plans readable caption phrases, applies bounded creative styling, keeps captions in safe frame regions away from faces and essential scene elements, and renders crisp MP4s with original audio preserved.

**100% private and offline:** runs entirely on your local machine with zero external API keys or cloud dependencies.

> **Production command:** `python -m magic_hour_subtitles input.mp4 -o output.mp4 --style v3 --dynamic-captions`  
> Add `--auto-classify-content` for hybrid category policy selection and `--caption-diagnostics` when reviewing runs.

---

## Visual Showcase

### 1. Typography & Curated Font Profiles
Magic Hour bundles 18 high-quality Google Fonts paired into 27 category-tuned profiles. Every genre—from creator social clips to cinematic stories—receives typography tailored to its tone.

![Typography Profiles Showcase](docs/assets/typography-profiles-showcase.jpg)

### 2. V3 Dynamic Captions & Semantic Word Reveals
Subtitles feature synchronized word reveals, bounded scale/glow accents, and intelligent semantic hero word emphasis that keeps viewers engaged without visual clutter.

![V3 Caption Review Beside Reference](docs/assets/phase-02-v3.png)

### 3. Content-Aware Creative Style Intelligence
Automatic profile matching dynamically coordinates typography hierarchy, emotional accents, and tone-matched emphasis based on lexical and visual scene cues.

![Creative Style Intelligence Contact Sheet](docs/assets/creative-style-contact-sheet.png)

### 4. Bounded Micro-Composition & Emphasis
Dual-layer typography styling elevates punchy terms and technical names while strictly honoring safe rendering envelopes.

![Style Composer Review](docs/assets/style-composer-emphasis.png)

### 5. Speaker-Adjacent & Cut-Aware Safe Placement
Sampled YOLO segmentation identifies subjects, speakers, and background clutter. Captions automatically lock into safe regions, never cover speaker faces, and maintain spatial continuity across camera cuts.

![Placement Stability Review](docs/assets/phase-03-placement.jpg)

### 6. Benchmark-Driven Quality Validation
Tested against industry baselines across diverse lighting conditions, aspect ratios, speech rates, and speaker layouts.

![Baseline & Comparison Review](docs/assets/phase-01-baseline.jpg)

---

## Features

- 🎙️ **Local Speech Transcription**: Word-level timestamps using `faster-whisper` with optional supplied-transcript alignment and English acoustic forced alignment.
- 🧠 **Content Classification & Policy Routing**: Automatic hybrid classification (lexical analysis + sampled visual frames) routes content to specialized planners (e.g. podcast interview, tech review, educational clip).
- 🎨 **Creative Style Intelligence**: 27 approved category-matched font pairings, semantic hero word highlighting, bounded scale/glow reveals, and emotion-aware accents.
- 🛡️ **Vision-Aware Safe Placement**: Computer vision (YOLO segmentation, clutter detection, motion analysis) protects speaker faces and upper-body regions.
- ✂️ **Scene Cut Stability**: Captions maintain placement across cuts during continuous speech; silent post-speech holds are cleanly trimmed at cut boundaries.
- 📐 **Safe Margins & Occlusion**: Optional foreground-behind-subject compositing when safe; never forces captions behind unreadable elements.
- ⚡ **Zero Cloud Dependencies**: Runs completely locally on CPU or CUDA GPU.

---

## Quick Start

### Installation

Requires **Python 3.10+**. FFmpeg is resolved through installed Python packages.

```bash
# Clone repository
git clone https://github.com/rahulsiiitm/magic-hour-subtitles.git
cd magic-hour-subtitles

# Install in editable mode
python -m pip install -e .
```

### Basic Usage

Render dynamic captions with the production V3 engine:

```bash
python -m magic_hour_subtitles input.mp4 -o output.mp4 \
  --style v3 \
  --dynamic-captions \
  --caption-diagnostics
```

### Auto-Classification (Hybrid Lexical + Visual)

Automatically determine video genre and route to the optimal creative styling policy:

```bash
python -m magic_hour_subtitles input.mp4 -o output.mp4 \
  --style v3 \
  --dynamic-captions \
  --auto-classify-content \
  --content-classifier hybrid \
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
| `--content-category <cat>` | Manually overrides category (`podcast-interview`, `product-tech`, etc.). |
| `--podcast-format <fmt>` | Sets podcast geometry: `short-clip` (<= 60s) or `long-form` (> 60s side-placement). |
| `--caption-style-preset <name>`| Selects an explicit creative preset (e.g. `creator-social`, `cinematic-serif`). |
| `--export-srt` | Exports an `.srt` subtitle file alongside the rendered MP4. |
| `--caption-diagnostics` | Emits detailed timing, placement, and classification JSON logs. |

Explore all parameters with:
```bash
python -m magic_hour_subtitles --help
```

---

## Pipeline Architecture

```mermaid
flowchart TD
    A[Input Video] --> B[Audio Extraction]
    A --> C[Sampled Visual Frames]
    
    B --> D[faster-whisper]
    D --> E[Acoustic Forced Alignment]
    E --> F[Phrase Chunker]
    F --> G[Semantic Analysis & Hero Words]
    
    C --> H[YOLO Segmentation & Clutter]
    C --> I[Motion & Scene Cut Detection]
    
    G --> J[Content Classifier]
    C --> J
    
    J --> K[Creative Style Intelligence]
    H --> L[Safe Placement Engine]
    I --> L
    
    K --> M[Pillow Frame Rasterizer]
    L --> M
    M --> N[FFmpeg Audio Remuxer]
    N --> O[Rendered MP4 Output]
```

### Module Responsibilities

| Subsystem | Core Modules | Primary Responsibility |
| --- | --- | --- |
| **Input & Timing** | `ffmpeg.py`, `transcriber.py`, `transcript_align.py`, `forced_alignment.py` | Media ingest, audio demuxing, and word-level timestamp generation. |
| **Caption Planning** | `caption_chunker*.py`, `caption_analysis.py`, `semantic_rules.py` | Linguistic chunking, tone detection, and expression role assignment. |
| **Creative Policy** | `content_classification.py`, `semantic_genre.py`, `visual_genre.py`, `style_profiles.py` | Content classification and approved typography/color pairing resolution. |
| **Geometry & Vision** | `layout.py`, `placement.py`, `podcast_placement.py`, `vision.py`, `occlusion.py` | Bounding box computation, YOLO subject safety, and safe anchor determination. |
| **Rendering** | `renderer.py`, `compositor.py`, `styles.py`, `typography.py` | Frame rasterization, reveal state rendering, and FFmpeg encoding. |
| **Interfaces & Benchmarks** | `cli.py`, `pipeline_support.py`, `scripts/`, `benchmarks/`, `tests/` | CLI interface, diagnostics, regression suite, and benchmark tools. |

---

## Safety & Placement Invariants

Magic Hour enforces strict invariant safety rules across all production rendering:

1. **No Top Placements**: Normal production candidate generation excludes all top/upper anchors. Manual top requests resolve to `bottom-center-safe`.
2. **Anchor Stability**: A continuously visible caption block keeps a single base anchor for its entire duration. Word animations alter opacity, scale, and reveals—never base spatial placement.
3. **Cut-Aware Hold Trimming**: Continuous speech flows across camera cuts; only silent post-speech holds are trimmed at cut boundaries to prevent jarring jumps.
4. **Subject Safety First**: Safe placement precedes occlusion compositing. Text is never shifted into illegible regions or placed over speaker faces.
5. **Deterministic Precedence**: Explicit user flags (`--caption-style-preset`, `--content-category`) always take strict precedence over automated classification heuristics.

---

## Testing & Benchmarks

The test suite contains over 690 automated test cases covering deterministic chunking, safe placement, typography metrics, and end-to-end pipeline execution.

```powershell
# Run all unit tests
python -m unittest discover -s tests -q

# Benchmark verification
python scripts/check_benchmark_environment.py
python scripts/generate_baselines.py --dry-run
python scripts/generate_baselines.py --video-id asus_product_tech
python scripts/evaluate_benchmarks.py --video-id asus_product_tech
```

---

## Documentation

- [System Architecture & Upgrade Guide](docs/SYSTEM_ARCHITECTURE.md)
- [Creative Style Intelligence V1](docs/CREATIVE_STYLE_V1.md)
- [Auto-Style Architecture](docs/AUTO_STYLE_ARCHITECTURE.md)
- [Podcast Placement Evaluation](docs/podcast-placement-v1.md)
- [Font Library & Typography Guide](docs/FONT_LIBRARY.md)
- [Interactive Colab Demo](notebooks/Magic_Hour_Dynamic_Subtitles_Demo.ipynb)
- [Benchmark Suite Documentation](benchmarks/README.md)

---

## License

This project is licensed under the [MIT License](LICENSE).
