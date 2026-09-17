# Local LLM/VLM caption planning

> [!NOTE]
> **EXPERIMENTAL LOCAL PLANNING**  
> This document details experimental local LLM/VLM per-caption formatting experiments.  
> **Target Architecture Evolution:** In the canonical target architecture, multimodal AI operates at the **Creative Director** level (evaluating context and ranking approved Design Systems) rather than raw per-caption formatting. See [docs/CREATIVE_ENGINE_ARCHITECTURE.md](../CREATIVE_ENGINE_ARCHITECTURE.md).


The V3 pipeline has an opt-in local planning path. It uses transcript
context to propose a video-wide identity and per-caption treatments. Optional
vision supplies timestamped scene descriptions/protected regions and reviews
actual rendered overlays. Prompts, frames, layout, fonts, timing, inference and
rasterization stay on the machine.

This is an implementation with offline acceptance tests, not a claim of measured
model quality. The development machine is CPU-only, so live planning latency and
creative preference still need measurement on representative clips.

## Configuration

No API key is required. Transformers downloads each selected model once into the
normal Hugging Face cache, then subsequent runs use the local files. A local
directory can be supplied instead of a model ID for fully offline startup.

| Variable | Meaning |
| --- | --- |
| `CREATIVE_LOCAL_MODEL` | Text model ID/directory; default `Qwen/Qwen2.5-0.5B-Instruct` |
| `CREATIVE_LOCAL_VISION_MODEL` | Vision model ID/directory; default `HuggingFaceTB/SmolVLM-256M-Instruct` |

The matching CLI options are `--local-creative-model` and
`--local-vision-model`. Model loading is lazy: text-only mode does not load the
VLM, and rendering without `--ai-creative` loads neither model.

```powershell
# Text context only:
.venv/Scripts/python.exe -m src input.mp4 -o output.mp4 --style-version v3 --ai-creative

# Add sampled frames, local audio cues, and one bounded visual repair pass:
.venv/Scripts/python.exe -m src input.mp4 -o output.mp4 --style-version v3 --ai-creative --ai-vision --ai-audio --ai-review

# No model calls: apply saved creative decisions to the matching source/timeline.
.venv/Scripts/python.exe -m src input.mp4 -o replay.mp4 --style-version v3 --creative-plan output.creative/plan.json
```

Replay avoids creative-model calls; normal transcription/alignment still runs
unless separately cached by the existing pipeline. Replay rejects mismatched
video bytes or caption text/timings. Use the same pipeline configuration when
comparing renders. Explicit caption presets keep their typography authoritative.

## Flow and ownership

1. Existing transcription, word alignment, caption analysis and category/style
   policies produce the normal baseline.
2. `context.py` samples up to eight frames, using observed cuts where available
   while retaining uniform temporal coverage. Frames remain in process and are
   decoded into PIL images only when local vision is enabled.
3. `planner.py` obtains visual observations, a three-font/four-color maximum
   video direction, then batches of 24 target captions with neighboring dialogue.
   Local acoustic cues include explicit caption IDs when `--ai-audio` is enabled.
4. `contracts.py` validates source word spans, IDs, registered available fonts,
   palette membership, scales, compositions, anchors and evidence references.
   Transcript/frame text is marked as source data, not model instructions.
5. `rendering.py` resolves actual font pairs, checks missing glyphs, supplies
   contrast treatment, measures full geometry and compiles approved captions
   through `LayoutEngine` and `SubtitleRenderer`. Invalid captions retain the
   exact baseline states. The model never controls raw timestamps or code.
6. Optional review examines up to four accepted captions composited on source
   frames. It can flag IDs for one repair request. Invalid/unavailable repairs
   restore flagged captions to baseline. Valid repairs pass deterministic checks
   again; there is no second VLM review or unbounded self-critique loop.

The existing video-wide and caption treatment concepts are preserved. Model
contracts describe additional source provenance and model-controlled fields;
they compile to the same styles and composition controls. No second renderer,
external agent loop, vector database, API dependency, or new ML dependency was
introduced; the project already depends on Transformers.

## Controls and deliberate constraints

- Fonts can differ across captions and between body/emphasis spans within one
  caption. A single video-wide font budget maintains coherence.
- Supported compositions: inline, hero second line, centered hero, balanced two
  lines. Layout may choose its existing safe fallback if a composition cannot fit.
- Colors are palette-bound; low-luminance proposed ink becomes white and uses a
  dark stroke. This is a conservative readability treatment, not a measured
  contrast guarantee for every background pixel.
- Animation is none/subtle/emphasis using existing timed reveals. Base placement
  stays fixed; no model-generated motion paths or transient anchor changes.
- **Placement is currently advisory and policy-constrained.** The model sees
  baseline anchor choices and must agree with the caption's category planner.
  It does not override the long-form safety planner or Shamani-centered short
  policy. New typography fits inside the baseline measured envelope, including
  an additional frame-bounds check. Invalid placement suggestions are rejected.
- VLM regions can veto nearby creative placements. They never substitute for
  detection and do not guarantee face/text/object safety. A veto restores the
  baseline, which may itself overlap content under the chosen category policy.
- Unknown glyphs, invalid spans, unavailable fonts, oversized compositions and
  malformed responses fail locally without changing speech.

Arbitrary model-directed repositioning is intentionally not enabled. A future
extension can let the model rank multiple geometrically validated candidates;
that needs separate placement acceptance tests and should not bypass hysteresis.

## Budgets, cache and diagnostics

First-release limits are 240 captions, 48,000 transcript characters, 100 words
per caption, eight context frames, four review frames, and 6,000 response tokens
per request. Captions beyond the count budget retain baseline rules. A transcript
exceeding the character budget retains the baseline rather than being silently
truncated. This is bounded section planning, not comprehensive long-video memory.

No new inference request starts after the ten-minute local planning budget.
Generation is deterministic (`do_sample=False`) and capped at 2,048 new tokens
per stage. Actual total time can include initial model download, model loading,
CPU generation, decoding, and rendering.

`<output-stem>.creative/` contains:

- `cache/vision`, `cache/direction`, `cache/captions`, `cache/review`, `cache/repair`:
  atomic JSON response caches keyed by backend, model, prompt, payload, images
  and contract version. Visual responses are independent of typography prompts.
- `plan.json`: accepted treatments with source/timeline fingerprint, usable for
  replay. It is written only when planning reaches the application step.
- `diagnostics.json`: stage status, rejections, observations, accepted IDs,
  review decisions, latency and available provider token usage.

These directories are ignored by Git. They can contain transcript-derived text
and model observations. Missing model files, failed downloads, inference errors,
or invalid JSON keep normal rendering available. A missing VLM does not prevent
text planning when vision and review are disabled.

## Verification and next acceptance gate

Offline tests cover invalid IDs/fonts/colors/scales/anchors, per-caption fallback,
local JSON extraction, cache replay without inference, source fingerprint mismatches, same-renderer
integration and exactly one visual repair request. The normal regression suite
remains the timing, placement and category safety baseline.

Before enabling this by default, compare rules-only, LLM-only and LLM+VLM on the
same held-out clips. Human-review contextual emphasis, readability, coherence and
creative variety; also measure rejection rates, overlap, token cost and latency.
Automated tests validate execution and constraints, not artistic superiority.

Current validation: **811 tests and 147 subtests pass**, with two existing Pillow
deprecation warnings. The offline replay demo applies three accepted font-role
treatments, renders baseline/contextual six-second videos, and fully decodes both
at 1280 x 720, 30 fps, 180 frames. Its rendered contact sheet was inspected.
Eight timestamped VLM image payloads were also checked against a decoded clip.

```powershell
.venv/Scripts/python.exe -m scripts.creative_planning.replay_demo
```

Demo outputs live in `outputs/creative_planning/replay_demo/`. Its plan is a
hand-authored integration fixture, explicitly labeled as **not live inference**.
