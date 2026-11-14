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

Recorded evaluations below use real local video clips. Dates and scopes matter:
color-stage checks do not measure complete render quality or identity accuracy.

### Processing time per template — 4 November 2026

Wall-clock CLI time from input to finished export, one run each, default
settings, run one at a time on an RTX 3050 Laptop GPU (4 GB). Every run is a
fresh process, so model loading is included. Short clips pay that fixed startup
cost over fewer seconds, so the per-second rate falls on longer footage.

| Template | Clip | Time | Seconds per second of footage |
|---|---|---|---|
| `overdrive` | `overdrive_racing_with_reference_audio` (23.8 s) | 54 s | 2.3 |
| `glow_script` | same | 62 s | 2.6 |
| `sara` | same | 68 s | 2.9 |
| `pastor` | same | 76 s | 3.2 |
| `redline_kinetic` | same | 91 s | 3.8 |
| `ezra` | same | 100 s | 4.2 |
| `redline_kinetic` | `spider_man_vs_smart_hulk` (158.1 s) | 292 s | 1.8 |

These are single warm runs, not averaged; expect a few seconds of run-to-run
noise. The first run after the models' files leave the OS disk cache is slower:
Overdrive took 92 s cold against 54 s warm on the same clip.
The lime behind-the-person experiments (SAM 2 matte) were not timed.

### Latest color review — 25 October 2026

Sara's production segmentation, emphasis and color stages were exercised on
**10 clips / 273 caption blocks**. **178 blocks contained accented words.**
Speech text and word times were frozen from source-verified plans; voice labels
were recomputed, with cached vision evidence and local CPU CLIP / WeSpeaker.
Placement and compositing were excluded.

| Review clip | Blocks | Character color | Subject / scene color | Gold fallback |
|---|---:|---:|---:|---:|
| Tom Holland interview | 25 | 25 | 0 | 0 |
| Smriti Mandhana interview | 22 | 10 | 0 | 12 |
| Spider-Man / Smart Hulk | 27 | 13 | 1 | 13 |
| ASUS product demo | 25 | 22 | 0 | 3 |
| YouTube interview | 26 | 0 | 1 | 25 |
| How to speak better | 48 | 1 | 1 | 46 |
| Real Steel | 28 | 2 | 4 | 22 |
| F1 editorial | 31 | 0 | 0 | 31 |
| Coco song | 14 | 2 | 3 | 9 |
| Kiki's Delivery Service | 27 | 7 | 7 | 13 |

These columns count **selected color sources**, including blocks with no accent
word. They are not success rates. Character color combines CLIP-family and
person-pixel decisions. Gold means the rules retained the authored fallback.

This ten-clip run preceded the final adjustment for consistent, dull character
colors across shots. The subsequent **Hulk recheck** used frozen caption intervals,
voice labels and emphasis with the updated production color resolver:

| Spoken interval | Selected accent | Result |
|---|---|---|
| 6.453–7.400 s | Red `#F33F48` | Spider-Man keeps his character color |
| 30.000–31.633 s | Gold `#E5C378` | Conflicting speaker evidence; unresolved |
| 45.512–46.153 s | Green `#3FF33F` | Hulk's green takes priority |
| 49.980–51.113 s | Gold `#E5C378` | Conflicting speaker evidence; unresolved |
| 56.345–56.920 s | Green `#3FF33F` | Hulk's green takes priority |

The green family was supported by **14 distinct frames across 6 shots**.
Because the measured pixels were too dull, the resolver used the accepted green
family's canonical hue, then adjusted it for readability.

Input hashes, configuration, exact source counts and recheck evidence are in
[the Sara revision 4 evaluation](benchmarks/evaluations/captions/sara_rev4.json).
Sara's color attribution remains under review: hand-only regions can acquire a
color, animated characters can split into appearance clusters, and voice conflicts
can leave a visible colored speaker on gold.

### Regression and export verification

| Check | Recorded result | Scope |
|---|---|---|
| Full local suite, 14 Nov 2026 | **2,511 passed · 226 subtests passed** | Windows / Python 3.12; handover cleanup on main `9aea801` |
| Worker acceptance, 14 Nov 2026 | **37 / 37 passed** | `verify_worker_renders` on `solo_podcast_short`: every template, look, user control and refusal through the JSON API; RTX 3050 4 GB |
| Template isolation replay, 28 Oct 2026 | **6 / 6 byte-identical** | Sealed Pastor, Sara, Ezra, Glow Script, Redline and Milo plans replayed on `tom_clean_12s` before and after the lime card merge; decoded video MD5 |
| Targeted suite after docs and package-extra updates | **92 passed** | Sara, color, voice and production/replay tests |
| [PR #59 CI](https://github.com/rahulsiiitm/magic-hour-intern/actions/runs/40206499907) | **Passed** | GitHub required pytest job; 3 min 45 s |
| Canonical production baseline, 15 Oct 2026 | **8 / 8 exports passed integrity checks** | Two portrait and six landscape inputs; earlier production snapshot |

The canonical result checks export integrity; it does not certify visual quality
or benchmark the latest Sara revision. See the [fixed behavior baseline](docs/INTEGRATION.md#fixed-behavior-defaults)
and [benchmark methodology](docs/BENCHMARKING.md) for the evaluation boundaries.
No end-to-end speed or human-labelled accuracy claim is derived from the color review.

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
| `qa/` | Collision checks and decoded-render verification |
| `pipeline.py` / `core/` | Orchestration and shared contracts |

See [architecture and replay](docs/ARCHITECTURE.md) for ownership and execution order.

## Templates

Normal mode provides conventional safe-area subtitles. Creative mode uses one
explicitly selected template; contextual model calls do not replace its design.

| Template | Design |
|---|---|
| `redline_kinetic` | Face-side kinetic text; measured acoustic emphasis in red, or the speaker's character colour |
| `sara` | IM Fell English; speaker-first character colors, shot color or gold fallback |
| `ezra` | Left-aligned Fraunces with one isolated big word |
| `glow_script` | White Inter glow with a Dancing Script hero word |
| `pastor` | Yellow Passion One Black headlines alternating with white support |
| `overdrive` | One wide capital word at a time, difference-blended; intense words fill the frame |
| `billboard` | Readable lime cards that move opposite the speaker and tuck behind them; look `classic` keeps the original one- or two-word cards with VEED's wipe |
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

Twelve templates are final and Eclipse is a draft. Spotlight and Redline
revision 9 (character colours only) await founder review. Source credits,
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
python -m magic_hour_subtitles input.mp4 -o normal.mp4 --subtitle-mode normal --no-ai-creative --no-ai-vision

# Sara, using its default face-side placement
python -m magic_hour_subtitles input.mp4 -o sara.mp4 --caption-style-preset sara --export-srt

# Render an existing plan without running inference again
python -m magic_hour_subtitles input.mp4 -o replay.mp4 --creative-plan sara.creative-plan.json
```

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
