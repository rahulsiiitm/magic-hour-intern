<div align="center">

# Magic Hour
### Local-first captions, designed for the scene.

Turn a video into word-timed subtitles with contextual styling, measured layout,
and motion—without handing the render to a hosted service.

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![MIT License](https://img.shields.io/badge/License-MIT-22c55e.svg)](LICENSE)
[![Architecture](https://img.shields.io/badge/Architecture-6%20modular%20layers-8b5cf6.svg)](docs/SYSTEM_ARCHITECTURE.md)
[![Inference](https://img.shields.io/badge/Inference-local%20models-06b6d4.svg)](docs/creative-planning/README.md)

</div>

<p align="center">
  <img src="docs/assets/typography-profiles-showcase.jpg" alt="Caption typography profiles showing social, geometric, and cinematic treatments" width="900">
</p>

<p align="center"><sub>One caption system, multiple typographic voices. Final styling depends on the selected mode, policy, and video.</sub></p>

## What it does

| 🎙️ Speech & timing | 🎥 Scene context | 🎨 Creative direction |
|:--|:--|:--|
| Local transcription, word alignment, phrase chunking, and prosody. | Visual analysis supplies scene and occupancy evidence to caption placement. | V3 can use a local LLM/VLM for bounded caption treatments and subject-aware accent selection. |

| 📐 Stable layout | ✨ Motion | 📦 One render path |
|:--|:--|:--|
| Captions are measured and kept inside frame and platform-safe bounds. | Word reveals, character reveals, small pops, and restrained bounce run inside the caption’s reserved space. | Approved styling flows through the existing layout and renderer; fallback retains deterministic V3 behavior. |

Inference is local and needs no hosted API key. A model may need to be downloaded
the first time unless it is already available in the local Ollama or Hugging Face
cache.

## Get started

Requires Python 3.10 or later. From a source checkout:

```powershell
python -m pip install -e ".[test]"
python -m src input.mp4 -o output.mp4 --style v3 --dynamic-captions
```

V3 enables local creative planning and vision by default. For deterministic
styling without creative or vision model inference:

```powershell
python -m src input.mp4 -o output.mp4 --no-ai-creative --no-ai-vision
```

Choose a video-grounded accent without contextual caption planning:

```powershell
python -m src input.mp4 -o output.mp4 --ai-palette --no-ai-creative
```

An explicit `--caption-accent-color '#RRGGBB'` is a user override and takes
priority over inferred color. See [how palette selection works](docs/subject-aware-palettes.md).

<details>
<summary><strong>Launch the local Web Studio</strong></summary>

Available from a source checkout; the Studio is not included in the installed
Python package.

```powershell
python scripts/run_web.py --host 127.0.0.1 --port 8080
```

Then open <http://127.0.0.1:8080>.

</details>

Run `python -m src --help` for all options. Common controls include
`--subtitle-mode`, `--auto-classify-content`, `--caption-style-preset`,
`--placement-engine`, and `--export-srt`.

## A modular pipeline

The layers describe ownership, not a rigid execution sequence. The orchestrator
coordinates visual and speech analysis as their dependencies require.

| Layer | Owns |
|:--|:--|
| **0 · Media** | Video probing, audio extraction, frame sampling |
| **1 · Understanding** | Visual evidence, classification, occupancy |
| **2 · Speech** | Transcription, alignment, normalization, chunking |
| **3 · Creative** | Semantics, style, palette, placement and motion intent |
| **4 · Layout** | Text measurement, wrapping, fitting and safe geometry |
| **5 · Render** | Rasterization, animation, compositing and export |

```text
src/                   Runtime layers, shared models, CLI, and pipeline
web/                   Source-checkout browser Studio
scripts/               Developer and evaluation entrypoints
assets/inputs/         Dedicated evaluation videos
tests/                 Unit and integration coverage
docs/                  Architecture, subsystem guides, and historical evidence
```

**Placement today:** `legacy` remains the production default. The measured
`spatiotemporal` engine is available with `--placement-engine spatiotemporal`,
but cross-video acceptance is still required before changing that default.
Read the [placement status and migration notes](docs/SPATIOTEMPORAL_PLACEMENT_ARCHITECTURE.md).

## See it in motion

<p align="center">
  <img src="docs/assets/asus-caption-preview.gif" alt="Looping preview of captions on the ASUS product video, with ASUS highlighted in bright red" width="360">
</p>

<p align="center"><sub>3.5-second excerpt from the generated ASUS render. The local LLM selected a measured video color for the accent; the brighter red is derived from that choice, not an ASUS-specific color rule.</sub></p>

## Next up

- **Validate the current color and weight decisions** across the dedicated
  portrait and landscape videos in `assets/inputs/`.
- **Grow the animation vocabulary** beyond the existing typewriter, pop, and
  restrained-bounce reveals—without moving a visible caption or changing word
  timing.
- **Finish spatiotemporal placement evaluation** before considering a production
  default change.

New evaluation runs use `assets/inputs/`, never `benchmarks/inputs/`. The current
clip list and benchmark workflow live in the [benchmark guide](benchmarks/README.md).

## Project guide

Start at the [documentation index](docs/README.md) for the current architecture,
creative planning, palettes, typography, placement, and clearly labeled
historical evaluations.

Run checks with:

```powershell
python -m pytest -q
```

## License

[MIT](LICENSE)
