# Local creative planning

V3 can use a local text model to propose video direction and caption-level
treatments. Optional local vision supplies sampled-frame observations and can
review selected rendered captions. Model output is validated and compiled into
the existing layout and renderer; invalid or unavailable planning falls back to
the deterministic V3 path. This is not a separate rendering pipeline.

## CLI and provider

Creative planning and vision are enabled by default for V3. Disable both for a
deterministic run without those model calls:

```powershell
python -m src input.mp4 -o output.mp4 --no-ai-creative --no-ai-vision
```

The default local model names are `llama3.2` for text and `moondream` for
vision. Override them with `--local-creative-model` and `--local-vision-model`,
or environment variables `CREATIVE_LOCAL_MODEL` and
`CREATIVE_LOCAL_VISION_MODEL`. Ollama is used for recognized Ollama tags or
when explicitly selected by the local backend configuration; other model IDs
use the local Transformers provider. Model availability and downloads depend on
the selected backend and local cache.

```powershell
# Text planning with the configured local provider
python -m src input.mp4 -o output.mp4 --ai-creative

# Explicitly enable visual review and a single bounded repair pass
python -m src input.mp4 -o output.mp4 --ai-creative --ai-vision --ai-review

# Replay saved creative decisions without creative-model calls
python -m src input.mp4 -o replay.mp4 --creative-plan output.creative/plan.json
```

`--ai-palette` can independently request video-grounded accent selection, even
with `--no-ai-creative`. Saved-plan replay does not make new creative-planning
calls. Speech transcription/alignment still follows the normal pipeline unless
its own cached inputs are available.

## Flow and safeguards

1. Existing speech, timing, classification, and style logic build the baseline.
2. Contextual planning gathers bounded transcript and sampled-frame context.
3. The response validator restricts IDs, text spans, registered fonts, palette
   colors, scales, compositions, anchors, and evidence references.
4. Accepted treatments are measured and rendered by the existing layout and
   subtitle renderer. Invalid or omitted treatments retain baseline behavior.
5. Optional visual review may request one bounded repair; repaired output is
   validated again, and invalid repairs revert to baseline.

The model cannot supply executable code or arbitrary timestamps. It does not
override hard layout bounds, policy placement constraints, or caption timing.
The palette selector is documented separately in
[Subject-aware palettes](../subject-aware-palettes.md).

## Limits, replay, and diagnostics

Planning is bounded to 240 captions; later captions retain baseline treatment.
Inference requests use the existing response cache and local provider budgets.
The output stem's `.creative/` directory may contain cached responses, a
source/timeline-bound `plan.json`, and `diagnostics.json`. These files may
contain transcript-derived text and visual observations; generated outputs are
ignored by Git.

Use the current test suite to verify behavior rather than copying historical
test counts into this guide:

```powershell
python -m pytest -q
```

Model quality, latency, fallback rate, readability, and creative coherence still
need evaluation across representative clips. Offline tests verify contracts and
fallbacks, not artistic quality.
