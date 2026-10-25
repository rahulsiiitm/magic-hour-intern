# Magic Hour Captions: Scene-Aware Caption Engine

![Magic Hour Captions Engine](docs/images/magic_hour_hero.png)

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![FFmpeg](https://img.shields.io/badge/Render-FFmpeg%20H.264-orange.svg)](https://ffmpeg.org/)
[![ASR](https://img.shields.io/badge/ASR-faster--whisper-green.svg)](https://github.com/SYSTRAN/faster-whisper)
[![Tests](https://img.shields.io/badge/Tests-pytest-informational.svg)](tests/)
[![License](https://img.shields.io/badge/License-MIT-lightgrey.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Integration_Ready-green.svg)]()

A local engine that turns a talking video into word-timed, designed captions.
It transcribes and force-aligns speech, reads the frame (faces, subjects,
burned-in text, platform UI), plans typography, placement and motion, then
renders the result deterministically to an H.264 export.

Captions are treated as a design problem, not a subtitle track. The engine
decides *which* word carries the emphasis, *where* a block can sit without
covering a face or an on-screen card, and *how* it enters, and it records every
decision in a replayable **CreativePlan** so a reviewed result renders the same
way every time without calling a model again.

---

## Why a Caption Engine

Most auto-caption tools pin text to the bottom of the frame and highlight the
current word. That breaks down on real footage: captions cover faces and lower
thirds, slide under TikTok/Reels buttons, drift seconds late under music, and
every template looks like the same template with a different font.

This project addresses each of those as a first-class step:

- **Timing:** Whisper words are force-aligned to the audio, and drifted spans
  are re-anchored near their ASR time. Clear attacks after pauses refine late
  letter-confidence spikes to the sound's onset. Redline and Sara composite
  directly on the export frame clock, with readable text on the onset frame.
- **Placement:** face-side and reading-line placement keep text beside the
  speaker and out of faces, subjects, burned-in cards and platform safe areas,
  holding one position per shot instead of jumping between blocks.
- **Design:** each template recreates one proven commercial caption style with
  high fidelity (fonts, hierarchy, glow, rhythm and motion), not a loose
  reinterpretation.
- **Redline emphasis:** every spoken phrase gets its strongest measured acoustic
  beat in red. Loudness, pitch elevation/rise and syllable-adjusted duration rank
  words after phrase contour removal; near ties favor the phrase-final content
  word, and function words need a clear acoustic margin. Missing audio uses a
  recorded fallback.
- **Reproducibility:** decisions are sealed into a CreativePlan; approved plans
  replay without inference.

---

## System Architecture

![System Architecture](docs/images/architecture_overview.png)

```text
video -> media -> understanding + speech -> creative -> CreativePlan
      -> layout approval -> deterministic render -> output
```

The numbered packages under `magic_hour_subtitles/` are strict ownership boundaries. Understanding and
speech can run interleaved; everything downstream consumes the sealed plan.

### Layer 0: Media (`magic_hour_subtitles/_0_media`)
- Probing, audio extraction, exact rational frame rates and source fingerprints.
- Encoding helpers shared by every export path.

### Layer 1: Understanding (`magic_hour_subtitles/_1_understanding`)
- Sampled-frame vision: faces and facing direction (YuNet), subjects (YOLO), motion and lip-motion maps.
- Occupancy tracking (`occupancy/`): spatial and temporal tracking for forbidden or costly regions such as burned-in text, subscribe cards, platform UI and modals.
- Content and visual genre profiling with a cached analysis bundle shared by every later layer.

### Layer 2: Speech (`magic_hour_subtitles/_2_speech`)
- Local transcription with faster-whisper, transcript normalization and forced word alignment with drift guarding.
- Greedy and clause-character chunking, prominence and optional acoustic prosody extraction.

### Layer 3: Creative (`magic_hour_subtitles/_3_creative`)
- Subsystems: `style/` (template registry, style presets, readability, specialized treatments), `palette/` (color schemes), `motion/` (keyframe motion engine), `placement/` (face-side epochs, reading lines, scene-cut detection, safe boundaries), `typography/` (font library, pairing contracts), `planning/` (contextual compiler), and `semantics/`.
- The CreativePlan compiler, which seals every typography, timing, placement and motion decision.

### Layer 4: Layout (`magic_hour_subtitles/_4_layout`)
- Text measurement, line breaking, balanced rows and shared fit per caption.
- Keyframe motion sampling on the exact overlay frame clock.
- Contrast/readability approval and containment of the animated footprint.

### Layer 5: Render (`magic_hour_subtitles/_5_render`)
- Deterministic rasterization of approved states, including Difference blending and behind-subject compositing.
- Every export is H.264 High `yuv420p` with `+faststart`, probed after encoding.

### Quality Assurance (`magic_hour_subtitles/qa`)
- Analytical interval collisions between placed captions and forbidden occupancy regions.
- Render QA with decoded-frame sampling (250 ms resolution) against `OccupancyTrack`.

### Process Isolation (`magic_hour_subtitles/isolated.py`)
- Independent process execution with hard timeouts, process tree termination (killing FFmpeg children), and cooperative cancellation.

### Studio (`web/`)
- A local web UI for uploading clips, choosing a template and reviewing exports.

`magic_hour_subtitles/pipeline.py` is the production orchestrator and `magic_hour_subtitles/core` holds shared
contracts. See [Architecture and replay](docs/ARCHITECTURE.md) for the full
runtime path.

---

## Templates

NORMAL is a product mode; CREATIVE renders one explicitly selected template.

| Template | Look | Status |
|---|---|---|
| `normal-subtitle` | Restrained body typography in Inter SemiBold at fixed phone-readable sizes (5% portrait / 6.7% landscape, version 2); conventional safe placement | Normal mode (Stable) |
| `redline_kinetic` | Face-side kinetic support/hero text with highest-acoustic-beat motorsport red keyword | Revision 8 (Final) |
| `sara` | IM Fell English with speaker-first character/scene accents, gold fallback, crisp shadow, balanced rows, per-word fade | Revision 4 color attribution under review; revision 3 typography final |
| `milo` | Lobster support around a solid white Anton anchor on the most meaningful word; landscape face-side composition | Final |
| `ezra` | Left-aligned Inter lines around one meaningful isolated Playfair Display word | Final |
| `glow_script` | VEED-style glowing white Inter line beside the speaker with a Dancing Script Bold hero word | Final |
| `pastor` | Yellow Anton headlines on about one block in three, kept off faces and in spoken order, calm fades | Final |

### Visual Examples

Each example is a frame from a real render: the production CLI on a plain
synthetic background with fixed timed words
(`python -m scripts.showcase.generate_readme_assets`).

#### Redline Kinetic (Revision 8)
*Face-side kinetic support/hero text. The Motorsport Red (`#FF2B00`) hero word
follows acoustic stress in real speech, so this silent example shows no hero.*
![Redline Kinetic Template](docs/images/template_redline_kinetic.png)

#### Sara
*Balanced-row serif typography in IM Fell English with a crisp shadow. This
preview shows the authored Champagne Gold fallback; revision 4 selects accents
from the speaking character, then the shot when no character is identified.*
![Sara Template](docs/images/template_sara.png)

#### Milo
*Lobster support around a solid white Anton anchor on the phrase's most meaningful word.*
![Milo Template](docs/images/template_milo.png)

#### Ezra
*Left-aligned Inter lines around one meaningful isolated Playfair Display word.*
![Ezra Template](docs/images/template_ezra.png)

#### Pastor
*Yellow Anton headlines over white support, on about one block in three.*
![Pastor Template](docs/images/template_pastor.png)

#### Glow Script
*A glowing white Inter line with a Dancing Script Bold hero word.*
![Glow Script Template](docs/images/template_glow_script.png)

#### Normal Subtitles (Version 2)
*Clean, phone-readable Inter SemiBold body typography strictly bounded by platform safe zones.*
![Normal Subtitles Mode](docs/images/template_normal.png)

Template details, revisions and known limitations live in
[Current templates](docs/TEMPLATES.md).

---

## Project Structure

```text
magic-hour-intern/
├── magic_hour_subtitles/
│   ├── _0_media/          # FFmpeg probing, extraction, encoding, identity
│   ├── _1_understanding/  # Vision (YuNet, YOLO), occupancy tracking, analysis cache
│   │   └── occupancy/     # Occupancy track, spatial/temporal detectors, registry
│   ├── _2_speech/         # Transcription (faster-whisper), alignment, chunking, prosody
│   ├── _3_creative/       # Templates, styles, placement, motion, typography, CreativePlan
│   │   ├── motion/        # Keyframe motion engine, reveal easing
│   │   ├── palette/       # Color palette definitions and registry
│   │   ├── placement/     # Face-side epochs, reading lines, spatiotemporal candidates
│   │   ├── planning/      # Contextual creative planning, plan compiler
│   │   ├── semantics/     # Semantic phrase prominence and boundary scoring
│   │   ├── style/         # Template catalog, presets, specialized treatments, readability
│   │   └── typography/    # Font registry, optical scaling, font pair contracts
│   ├── _4_layout/         # Measurement, fitting, keyframe sampling, contrast approval
│   ├── _5_render/         # Subtitle rasterization, difference blending, compositor
│   ├── core/              # Shared data models, contracts, pipeline support
│   ├── qa/                # Exact interval collision checks, render QA metrics
│   ├── isolated.py        # Process isolation, hard timeout, and process-tree cleanup
│   ├── cli.py             # Command-line entry point
│   └── pipeline.py        # Production orchestrator
├── web/                   # Studio web UI and local server (single-job queue, 30m timeout)
├── scripts/
│   ├── benchmark/         # Dataset evaluation and competitor comparison runners
│   ├── diagnostics/       # Diagnostic tooling and probe scripts
│   ├── maintenance/       # Repository hygiene and verification helpers
│   ├── showcase/          # Visual asset generation, font previews, caption comparisons
│   └── run_web.py         # Studio UI launcher
├── benchmarks/            # Dataset metadata, manifests, evaluation specifications
├── assets/
│   ├── fonts/             # Bundled verified fonts (Inter, Anton, Lobster, Playfair, etc.)
│   ├── models/            # Tracked YuNet face detector ONNX model
│   └── inputs/            # Curated reference evaluation video footage
├── docs/
│   ├── images/            # Showcase images and architecture diagrams
│   └── *.md               # Architecture, templates, placement, fonts, benchmarking guides
└── tests/                 # 2,200+ subsystem tests (pytest)
```

---

## Getting Started

### Prerequisites
- Python 3.10 or newer
- FFmpeg (a static build is fetched through the declared dependencies)
- Local model assets for ASR and vision; a GPU is optional
- Optional: [Ollama](https://ollama.com/) for contextual planning (`llama3.2`)
  and vision review (`moondream`)

### Installation

```powershell
git clone https://github.com/rahulsiiitm/magic-hour-intern.git
cd magic-hour-intern
python -m venv .venv
.venv\Scripts\activate
python -m pip install -e ".[test]"
```

The package also installs a `magic-hour-subtitles` command equivalent to
`python -m magic_hour_subtitles`.

Sara's optional local voice pass needs ONNX Runtime
(`python -m pip install -e ".[speaker-voices]"`) and a separately provisioned WeSpeaker model. Character
colors need cached CLIP weights. Rendering does not download either model;
missing models retain the documented fallbacks. See
[Sara model requirements and color rules](docs/TEMPLATES.md#sara-tscaps-reference-recreation).

---

## Examples

The CLI turns on contextual planning and vision by default. The examples below
switch those optional model calls off with `--no-ai-creative --no-ai-vision`
where they are not needed, so the run is fully deterministic.

**Plain subtitles** with fixed bottom-center safe placement:

```powershell
python -m magic_hour_subtitles interview.mp4 -o normal.mp4 --subtitle-mode normal --no-ai-creative --no-ai-vision
```

**A creative template.** Sara uses face-side placement by default:

```powershell
python -m magic_hour_subtitles interview.mp4 -o sara.mp4 --caption-style-preset sara
```

**Sara on its classic centered reading line:**

```powershell
python -m magic_hour_subtitles interview.mp4 -o sara_classic.mp4 --caption-style-preset sara --sara-placement-policy classic
```

**A vertical short** that keeps captions clear of the platform's on-screen UI:

```powershell
python -m magic_hour_subtitles short.mp4 -o reel.mp4 --caption-style-preset redline_kinetic --preset reels
```

**Guide recognition** for names and jargon, and export an `.srt` as well:

```powershell
python -m magic_hour_subtitles talk.mp4 -o talk_captioned.mp4 --caption-style-preset sara --whisper-prompt "Smriti Mandhana, Magic Hour" --export-srt
```

**Use words already timed elsewhere** (`timed-words.v1` JSON, see
[Integration](docs/INTEGRATION.md)); ASR is skipped, alignment still runs:

```powershell
python -m magic_hour_subtitles talk.mp4 -o talk_captioned.mp4 --caption-style-preset sara --timed-words talk.words.json
```

**Replay a reviewed result.** Every creative export writes a plan next to the
video (`sara.creative-plan.json`). Replaying it renders the same captions with
no model calls:

```powershell
python -m magic_hour_subtitles interview.mp4 -o sara_again.mp4 --creative-plan sara.creative-plan.json
```

**Studio**, the local web UI:

```powershell
python scripts/run_web.py --host 127.0.0.1 --port 8080
```

Studio runs one job at a time with eight waiting slots and a 30-minute timeout.
Use `--job-timeout SECONDS` to change the running limit. Cancellation stops the
worker process and its encoder children. See [integration](docs/INTEGRATION.md)
for execution, logging and cache configuration.

**Google Colab.** [`notebooks/Magic_Hour_Dynamic_Subtitles_Demo.ipynb`](notebooks/Magic_Hour_Dynamic_Subtitles_Demo.ipynb)
installs the project (from `requirements-colab.txt`), uploads a video, picks a
template and renders it on a Colab GPU. The repository is private, so add a
GitHub token with read access as the Colab secret `GH_TOKEN` first.

Run `python -m magic_hour_subtitles --help` for every option.

---

## Testing

```powershell
python -m pytest -q
python -m pytest -q tests/test_placement.py
python -m pytest -q -k sara
```

Tests are organized by subsystem. The suite protects speech timing, placement
safety, current templates, saved-plan compatibility, real encoded exports and
Studio media boundaries, and enforces that layout and render never reinterpret
creative decisions. Ordinary tests need no GPU, network or model download; a few
integration tests need the dedicated clips in `assets/inputs`. Run the full suite after any change that crosses a layer boundary.

Evaluation renders follow [Benchmarking](docs/BENCHMARKING.md) and write only to
ignored locations such as `benchmarks/generated/`.

---

## Roadmap and Current Status

### Phase 1: Foundation
- [x] Layered architecture with one owner per concept
- [x] Local transcription, forced alignment and canonical speech plan
- [x] Deterministic renderer with validated H.264 exports
- [x] CreativePlan sealing and model-free replay

### Phase 2: Scene Understanding and Placement
- [x] Face, subject and burned-in text evidence with a shared analysis cache
- [x] Platform safe areas for TikTok, Reels and Shorts
- [x] Face-side placement held per shot, with dark same-set cut detection
- [x] Verified lower-center fallback that clears on-screen cards
- [ ] Promote `spatiotemporal` placement after cross-clip acceptance
      (`legacy` remains the default)

### Phase 3: Template Library
- [x] Redline revision 8 face-side placement
- [x] Sara revision 3 with face-side placement and Champagne Gold emphasis
- [x] Keyframe motion engine on the exact overlay frame clock
- [x] Offer every manual template (Milo, Ezra, glow script, Pastor) in Studio
- [x] Remove the draft templates in favour of full-fidelity recreations
- [x] Founder review of all six base template designs
- [ ] Cross-video acceptance of Sara revision 4 character-color attribution

### Phase 4: Speech Robustness
- [x] Drift-guarded alignment for music and sound effects
- [x] Retire the unpromoted global phrase chunker (greedy measured better)

### Phase 5: Cleanup and Migrations
- [ ] Move old preset and saved-artifact loading to an explicit boundary
- [ ] Retire `style_v1/v2/v3` renderer snapshots once replay equivalence
      fixtures exist
- [ ] Migrate benchmark tooling off historical metadata names

### Phase 6: Product
- [ ] Auto Designer, which picks a template from the content (not implemented)
- [ ] Magic Hour HQ integration

Deferred migrations and their blockers are recorded in
[Architecture](docs/ARCHITECTURE.md#protected-migrations).

---

## Documentation

- [Architecture and replay](docs/ARCHITECTURE.md)
- [Current templates](docs/TEMPLATES.md)
- [Placement contracts and acceptance status](docs/PLACEMENT.md)
- [Fonts and asset validation](docs/FONT_LIBRARY.md)
- [Benchmarking](docs/BENCHMARKING.md)
- [Integration contract and open HQ questions](docs/INTEGRATION.md)

Contributors should read [AGENTS.md](AGENTS.md), the repository operating policy.

---

## License

This project is licensed under the MIT License; see [LICENSE](LICENSE).
Template recreations credit their sources in
[Current templates](docs/TEMPLATES.md), and bundled fonts are covered in
[Fonts and asset validation](docs/FONT_LIBRARY.md).

---

## Author

**Rahul**
B.Tech, Computer Science & Engineering (AI & Data Science), IIIT Manipur
