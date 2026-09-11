# Magic Hour Dynamic Subtitles

Local, content-aware subtitle generation for video. Magic Hour transcribes speech, plans readable caption phrases, applies bounded creative styling, keeps captions in safe frame regions, and renders an MP4 with the source audio preserved. It runs without an API key.

> **Current production path:** use `--style v3 --dynamic-captions`. Add `--auto-classify-content` for category-driven policy selection and `--caption-diagnostics` when reviewing a run.

## What is working

- Local word-level transcription, optional supplied-transcript alignment, and English acoustic alignment.
- Deterministic caption chunking, tone/keyword analysis, expression roles, and a V3 phrase-aware chunker.
- Bundled typography, responsive layout, word reveals, and V3 creative direction: font pairing, glow, keyword entry anchors, and bounded scaling.
- Optional content-category routing from transcript and visual evidence; explicit category, style, and preset choices win.
- Sampled YOLO segmentation, clutter/motion/cut analysis, safe placement, protected upper-person regions, optional foreground-over-text compositing, and podcast placement persistence.
- CLI, Python API, Colab notebook, benchmark scripts, and cross-platform unit tests.

## Visual progress

These are saved review snapshots, not an automated score or a claim that every source video will look the same.

| Phase | Evidence |
| --- | --- |
| 1. Baseline caption rendering and benchmark comparison | ![Baseline and comparison review](docs/assets/phase-01-baseline.jpg) |
| 2. V3 typography, semantic hero word, and reveal treatment | ![V3 review beside reference](docs/assets/phase-02-v3.png) |
| 3. Stable, cut-aware placement across a podcast sequence | ![Placement stability before and after review](docs/assets/phase-03-placement.jpg) |

## Quick start

Python 3.10+ is required. FFmpeg is resolved through installed Python packages; the first transcription or vision run can download model weights to the local cache.

```powershell
git clone https://github.com/rahulsiiitm/magic-hour-subtitles.git
cd magic-hour-subtitles
python -m pip install -e .

python -m magic_hour_subtitles input.mp4 -o output.mp4 `
  --style v3 --dynamic-captions --caption-diagnostics
```

For automatic category policy selection:

```powershell
python -m magic_hour_subtitles input.mp4 -o output.mp4 `
  --style v3 --dynamic-captions --auto-classify-content `
  --content-classifier hybrid --caption-diagnostics
```

Useful opt-ins:

- `--phrase-aware-chunking` — V3 global phrase chunker.
- `--smart-placement` — sampled visual evidence selects safe production anchors.
- `--behind-subject` — eligible foreground masks are composited over text after placement; this never moves text toward a subject.
- `--content-category podcast-interview` — select the specialised podcast planner; overrides automatic classification.
- Podcast/talking-head videos at or below 60 seconds are classified as `short-clip`; longer ones as `long-form`. Long-form side captions use the dedicated planner's safe speaker-adjacent geometry; short clips keep the previous geometry until their creative direction is defined. Use `--podcast-format short-clip|long-form` to override it.
- `--caption-style-preset <name>` — select an approved explicit V3 creative preset.
- `--export-srt` — also write an SRT beside the MP4.

Run `python -m magic_hour_subtitles --help` for every control. The [Colab notebook](notebooks/Magic_Hour_Dynamic_Subtitles_Demo.ipynb) is the shortest interactive route.

## Pipeline

```text
input video
  ├─ audio → faster-whisper → optional transcript/acoustic alignment
  │        → token normalization → caption chunking → semantics
  │        → optional category fusion → V3 creative direction
  └─ sampled frames → segmentation + clutter + motion + scene cuts
                              ↓
                  layout + safe placement
                              ↓
             optional foreground compositing
                              ↓
            Pillow caption rendering → FFmpeg MP4
```

[`magic_hour_subtitles/pipeline.py`](magic_hour_subtitles/pipeline.py) orchestrates the flow. Major responsibilities remain separated:

| Domain | Main modules | Responsibility |
| --- | --- | --- |
| Input and timing | `ffmpeg.py`, `transcriber.py`, `transcript_align.py`, `forced_alignment.py`, `transcript_normalizer.py` | Read media and create timed words. |
| Caption planning | `caption_chunker*.py`, `caption_analysis.py`, `semantic_rules.py` | Build phrases, tones, keywords, and roles. |
| Creative policy | `content_classification.py`, `semantic_genre.py`, `visual_genre.py`, `style_profiles.py`, `creative_*` | Classify/rout content and choose approved treatments. |
| Geometry and safety | `layout.py`, `placement.py`, `podcast_placement.py`, `vision.py`, `occlusion.py` | Measure text, select a stable safe anchor, and decide foreground eligibility. |
| Rendering | `renderer.py`, `compositor.py`, `styles.py`, `typography.py` | Draw caption states and encode source-audio MP4s. |
| Interfaces and evidence | `cli.py`, `pipeline_support.py`, `scripts/`, `benchmarks/`, `tests/` | Expose the product, diagnostics, benchmarks, and regression coverage. |

Read [the architecture and upgrade guide](docs/SYSTEM_ARCHITECTURE.md) before starting the next system upgrade.

## Safety invariants

- Production candidates exclude top and upper anchors. A manual top request resolves to `bottom-center-safe`.
- A visible caption block keeps one base anchor for its entire segment. Local animation changes appearance, never base placement.
- Speech continues across cuts; only silent post-speech holds are trimmed at a cut.
- Placement comes before occlusion. Foreground compositing is opportunistic and may be rejected for readability or upper-person safety.
- Explicit category, style, and preset choices take precedence over automatic classification.

## Evaluation and tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -q

python scripts/check_benchmark_environment.py
python scripts/generate_baselines.py --dry-run
python scripts/generate_baselines.py --video-id asus_product_tech
python scripts/evaluate_benchmarks.py --video-id asus_product_tech
```

The current local audit ran **690 unittest cases** successfully. Those tests cover deterministic planning, policy routing, rendering state, placement, and API integration. They are not a substitute for reviewing encoded output on representative real-video benchmarks; see [benchmarks/README.md](benchmarks/README.md).

## Repository map

```text
magic_hour_subtitles/   Product package
tests/                  Unit and integration-style regression tests
scripts/                Benchmark, evaluation, diagnosis, and experiment entry points
benchmarks/             Inputs, manifests, reports, and review workflow
docs/                   Architecture, experiments, evaluation, and upgrade records
docs/assets/            Curated README review images
notebooks/              Interactive Colab demonstration
```

## Documentation

- [System architecture and next-upgrade guide](docs/SYSTEM_ARCHITECTURE.md)
- [Current codebase audit](CODEBASE_AUDIT.md)
- [Automatic style architecture](docs/AUTO_STYLE_ARCHITECTURE.md)
- [Creative Style Intelligence V1](docs/CREATIVE_STYLE_V1.md)
- [Podcast placement V1.1 evaluation](docs/podcast-placement-v1.md)
- [Benchmark workflow](benchmarks/README.md)

## Limitations

- Output quality depends on speech clarity, source composition, segmentation quality, and local model/runtime cache.
- The heuristic classifier is the default; semantic/visual classification should be benchmarked before becoming a hard product decision.
- Upper-person protection is conservative segmentation geometry, not face recognition.
- Long or unusual multilingual/numeric speech may need a supplied transcript; acoustic alignment currently targets English.
- GPU is recommended; CPU fallback can make transcription and vision slow.

## License

[MIT](LICENSE)
