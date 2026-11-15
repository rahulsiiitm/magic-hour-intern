<h1 align="center">Magic Hour Captions</h1>

<p align="center">
  <strong>A local video-captioning engine that connects speech timing, visual understanding, typography, and deterministic rendering.</strong>
</p>

<p align="center">
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10+" /></a>
  <a href="docs/ARCHITECTURE.md"><img src="https://img.shields.io/badge/Rendering-FFmpeg-007808?style=for-the-badge&logo=ffmpeg&logoColor=white" alt="FFmpeg rendering" /></a>
  <a href="docs/TEMPLATES.md"><img src="https://img.shields.io/badge/Templates-12%20Final-7C3AED?style=for-the-badge" alt="Twelve final templates" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-555555?style=for-the-badge" alt="MIT license" /></a>
</p>

<p align="center">
  <a href="#measured-results">Measured results</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#templates">Templates</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="docs/INTEGRATION.md">Integration</a>
</p>

---

## Overview

This engine turns video into word-timed captions and an H.264 export. It runs
local transcription and alignment, analyzes faces, subjects and occupied regions,
chooses emphasis and placement, then seals the result into a **CreativePlan**.
That plan can be inspected, saved and replayed without running inference again.

The engineering problem extends beyond recognizing speech: captions need to
arrive on the spoken word, survive scene cuts, stay clear of faces and existing
text, and retain the selected template's typography and motion.

The project combines learned perception with explicit rules: models supply speech
and visual evidence; deterministic code handles boundaries, fit, fallback decisions
and replay. The CLI and Python API use the same production pipeline.

## Measured Results

Current evidence for the handover state (15 November 2026, `main` after PRs
#123-#125; Windows, Python 3.12, RTX 3050 Laptop GPU, 4 GB):

| Check | Result | Scope |
|---|---|---|
| Full test suite | **2,049 passed · 226 subtests passed** | `python -m pytest -q` |
| Worker acceptance | **37 / 37 passed** on a portrait and on a landscape clip | `verify_worker_renders`: every template, look, user control and refusal through the JSON API |
| Settings matrix | **214 cases pass** | Every template and look in both orientations; every allowed control alone and combined; all 18 fonts; every refusal; TikTok, Reels and Shorts safe areas; SRT export; supplied word timings |
| Stability | **Frame-identical** | All 13 templates and their looks re-rendered from scratch with caches off, and replayed from their saved plans |
| Restyle | **2-8x faster** | A second style on the same video reuses speech and analysis: 9-24 s instead of 26-46 s for caption templates, about 20 s instead of 129-166 s for behind-the-speaker templates (10 s clip) |

Speed, memory and long-video limits are measured in
[sizing and limits](docs/INTEGRATION.md#sizing-and-limits); per-template
evaluations and their limits are in [the template guide](docs/TEMPLATES.md) and
`benchmarks/evaluations/`. A passing test or valid MP4 does not replace visual review.

---

## Architecture

```text
                         Input video / supplied words
                                      │
                    ┌─────────────────┴─────────────────┐
                    ▼                                   ▼
           Speech evidence                      Visual evidence
       transcription · alignment            faces · subjects · motion
       voice labels · word timing           cuts · text/UI occupancy
                    │                                   │
                    └─────────────────┬─────────────────┘
                                      ▼
                          Caption design and layout
                     segmentation · emphasis · color
                     typography · placement · motion
                                      │
                                      ▼
                                CreativePlan
                      sealed decisions + safety evidence
                                      │
                                      ▼
                           Deterministic rendering
                         H.264 MP4 · optional SRT
                                      │
                                      └── saved plan → replay
```

| Owner | Responsibility |
|---|---|
| `_0_media/` | FFmpeg probing, extraction, source identity and encoding |
| `_1_understanding/` | Sampled vision, face/subject evidence, occupancy and cache |
| `_2_speech/` | Faster-Whisper, alignment, normalization, chunking and voice labels |
| `_3_creative/` | Templates, emphasis, character/scene palettes, placement and plan compilation |
| `_4_layout/` | Text measurement, wrapping, motion sampling and layout approval |
| `_5_render/` | Rasterization, compositing and export |
| `pipeline.py` / `core/` | Orchestration and shared contracts |

See [architecture and replay](docs/ARCHITECTURE.md) for ownership and execution order.

## Templates

Normal mode provides conventional safe-area subtitles. Creative mode uses one
explicitly selected template, which owns its typography, colour, placement and
motion; no language model designs captions.

| Template | Design |
|---|---|
| `redline_kinetic` | Face-side kinetic text; measured acoustic emphasis in red, or the speaker's character colour |
| `sara` | IM Fell English; speaker-first character colors, shot color or gold fallback |
| `ezra` | Left-aligned Fraunces with one isolated big word |
| `glow_script` | White Inter glow with a Dancing Script hero word |
| `pastor` | Yellow Passion One Black headlines alternating with white support |
| `overdrive` | One wide capital word at a time, difference-blended; intense words fill the frame |
| `billboard` | Readable lime cards that move opposite the speaker and tuck behind them; look `classic` keeps the original one- or two-word head-anchored cards |
| `skyline` | Last word(s) in huge lime capitals behind the speaker |
| `horizon` | First word(s) in big pale-yellow Gloock hanging from the picture's top edge, the rest small under it |
| `eclipse` | Short punch lines in huge capitals behind the speaker's head, the rest small (draft) |
| `swatch` | Ransom-note letters, each cut from a different magazine, beside the face |
| `caret` | Bricolage Grotesque beside the face, typing on letter by letter |
| `spotlight` | Bold capitals with a violet pill moving behind the spoken word (karaoke) |

To add a template, follow [Adding a template](docs/TEMPLATES.md#adding-a-template).

### Examples

Each still is one frame of a production CLI render of a dedicated
`assets/inputs` clip, exported with `python -m scripts.showcase.generate_readme_assets`.

| | |
|---|---|
| ![Redline Kinetic on Spider-Man vs Smart Hulk](docs/images/template_redline_kinetic.jpg) | ![Sara on the Kiki's Delivery Service trailer](docs/images/template_sara.jpg) |
| **Redline Kinetic**: the acoustically stressed word in red, beside the face (`spider_man_vs_smart_hulk`, 49.2 s) | **Sara**: IM Fell English with the speaker's character color (`kikis_delivery_service_trailer`, 12.6 s) |
| ![Glow Script on a Tom Holland interview](docs/images/template_glow_script.jpg) | ![Billboard on the Smriti Mandhana interview](docs/images/template_billboard.jpg) |
| **Glow Script**: white Inter glow with a Dancing Script hero word (`tom_holland_social_anxiety_01`, 17.4 s) | **Billboard** (earlier revision): the caption on a lime card matted behind the speaker (`smriti_mandhana_emotions_interview_clip`, 11.85 s) |

| | |
|---|---|
| ![Ezra on a portrait podcast](docs/images/template_ezra.jpg) | ![Pastor on a portrait product unboxing](docs/images/template_pastor.jpg) |
| **Ezra**: left-aligned Fraunces with one isolated big word (`solo_podcast_short`, 9.6 s) | **Pastor**: a yellow headline over white support (`asus_product_tech`, 23.6 s) |

Twelve templates are final and Eclipse is a draft. Awaiting founder review:
Spotlight (revision 2), Redline revision 9 (character colours only) and
Billboard revision 5 (no wipe on the `classic` look). Source credits,
revisions and limitations live in [the template guide](docs/TEMPLATES.md).

## Quick Start

Requires Python 3.10+ and FFmpeg (bundled through `imageio-ffmpeg`). A GPU is
optional. Fonts and the YuNet detector are included; every other model weight
is fetched once at a pinned revision by `provision`.

```powershell
git clone https://github.com/rahulsiiitm/magic-hour-intern.git
cd magic-hour-intern
python -m venv .venv
.venv\Scripts\activate
python -m pip install -e ".[test]"
```

On Linux/macOS, activate with `source .venv/bin/activate`.

```powershell
# Character colours and behind-the-speaker templates need the optional packages
python -m pip install -e ".[speaker-voices]" timm einops kornia
$env:SAM2_BUILD_CUDA = "0"; python -m pip install --no-build-isolation sam2==1.1.0

# Download every model weight (verified), then see what this machine can render
python -m magic_hour_subtitles.api provision
python -m magic_hour_subtitles.api check
```

```powershell
# Conventional subtitles
python -m magic_hour_subtitles input.mp4 -o normal.mp4 --subtitle-mode normal

# Sara, using its default face-side placement
python -m magic_hour_subtitles input.mp4 -o sara.mp4 --caption-style-preset sara --export-srt

# Render an existing plan without running inference again
python -m magic_hour_subtitles input.mp4 -o replay.mp4 --creative-plan sara.creative-plan.json

# A template's look, and the user's font, colours and border
python -m magic_hour_subtitles input.mp4 -o swatch.mp4 --caption-style-preset swatch --template-variant chaotic
python -m magic_hour_subtitles input.mp4 -o spotlight.mp4 --caption-style-preset spotlight --override-font anton --override-text-color "#FFE14D" --override-highlight-color "#E5262B" --override-border-color "#000000"
```

Each template allows only the controls that fit its design; `api catalog`
lists them per template, and [user overrides](docs/TEMPLATES.md#user-overrides)
explains each one.

Renders never download weights. Without the character-colour models (CLIP,
WeSpeaker) Sara, Redline and Pastor fall back to fewer colours, which `check`
reports as `degraded`.

The [integration guide](docs/INTEGRATION.md) is the handoff document: the JSON
API, worker setup, quality gate, caches, supplied word timing, cancellation and
output contracts.

## Verification

```powershell
python -m pytest -q
python -m pytest -q tests/test_scene_accent.py tests/test_speaker_voices.py tests/test_sara.py
python -m scripts.diagnostics.check_benchmark_environment
```

On a GPU machine, the acceptance run renders every template, look and user
control through the JSON API and checks the refusals (exit code 0 only when
all pass):

```powershell
python -m scripts.diagnostics.verify_worker_renders --video clip.mp4
```

Ordinary unit tests use deterministic fixtures. Media/integration evaluations
have explicit input and environment requirements. Keep generated outputs under
ignored directories; use [the benchmarking guide](docs/BENCHMARKING.md) and current
manifests when reproducing evaluations. A passing test or valid MP4 does not
replace visual review.

## Documentation

- [Architecture and CreativePlan replay](docs/ARCHITECTURE.md)
- [Template behavior and acceptance status](docs/TEMPLATES.md)
- [Placement policies and safety](docs/PLACEMENT.md)
- [Benchmarks and reproduction](docs/BENCHMARKING.md)
- [Python API and integration](docs/INTEGRATION.md)
- [Fonts and asset provenance](docs/FONT_LIBRARY.md)
- [Repository operating policy](AGENTS.md)

## License and Author

MIT — see [LICENSE](LICENSE). Template source credits and font-specific licenses
are documented in the guides above.

**Rahul Sharma** · Computer Science & Engineering (AI & Data Science), IIIT Manipur
