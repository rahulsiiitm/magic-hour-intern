# Creative Plan V2 contract

> [!NOTE]
> **EXPERIMENTAL / HISTORICAL SPECIFICATION**  
> This document describes the experimental V2 local contextual planner (`src/_3_creative/planning/creative_planning`).  
> **Target Architecture Evolution:** In the canonical target architecture, LLM/VLM reasoning operates at the **Creative Director** level (evaluating context and ranking approved Design Systems) rather than line-by-line per-caption formatting. See [docs/CREATIVE_ENGINE_ARCHITECTURE.md](CREATIVE_ENGINE_ARCHITECTURE.md).

This document describes `creative-plan-2`, implemented in the
`src/_3_creative/planning/creative_planning` package. It does not describe the older
experimental creative planners.

## Runtime

The production pipeline creates its deterministic baseline first, then calls
`run_contextual_planning()` when AI creative planning is enabled. The planner
selects a video direction and emits caption treatments. Valid treatments compile
into the existing V3 `LayoutEngine`, typography measurement and `SubtitleRenderer`.
AI creative planning and scene vision are enabled by default in the CLI and
`PipelineConfig`. Use `--no-ai-vision` for text-only planning or
`--no-ai-creative` to disable both. API callers can set `ai_creative=False`,
which also disables vision. AI review remains opt-in. Legacy render versions
require opting out of AI creative planning. Disabling AI leaves the deterministic
path unchanged.

## Treatment JSON

```json
{
  "caption_id": 0,
  "emphasis": [2],
  "lines": [
    {
      "word_start": 0,
      "word_end": 2,
      "primary_font": "manrope_medium",
      "keyword_font": "manrope_extra_bold",
      "primary_scale": 0.92,
      "keyword_scale": 1.05,
      "primary_color": "#FFFFFF",
      "keyword_color": "#EADC52",
      "alignment": "center"
    },
    {
      "word_start": 2,
      "word_end": 3,
      "primary_font": "manrope_medium",
      "keyword_font": "anton_regular",
      "primary_scale": 1.2,
      "keyword_scale": 1.42,
      "primary_color": "#FFFFFF",
      "keyword_color": "#EADC52",
      "alignment": "center"
    }
  ],
  "anchor": "bottom-center-safe",
  "uppercase": false,
  "animation": "subtle",
  "reason": "A quiet lead-in followed by the key conclusion",
  "evidence": []
}
```

Ranges refer to original caption words; `word_end` is exclusive. One or two
nonempty contiguous ranges must cover every original word exactly once in order.
No per-word creative styles or replacement text are accepted. The emphasis span
contains at most three contiguous original-word indices, assigning KEYWORD;
all remaining words are PRIMARY. Uppercase applies to the keyword span.

Every line independently selects its two fonts, two scales, two palette colors,
and left/center/right alignment. PRIMARY scale is 0.65–1.5; KEYWORD scale is
0.65–1.8. Both multiply the resolved video base font size independently. Explicit
line ranges bypass automatic wrapping. Shared conservative vertical metrics
reserve room for both lines and supported onset animation.

Video direction retains one to three unique on-disk registered fonts and one to
four colors. Treatment fonts/colors must belong to that direction. Provider
normalization may supply missing scale/alignment defaults or substitute a
valid direction font/color. It never repairs broken line coverage or converts
a top request into an accepted placement.

## Geometry and fallback

A treatment establishes its own measured box rather than fitting the baseline
box. Semantic middle/lower/bottom anchors use existing position fractions;
top/upper anchors are rejected. Ink must fit layout margins and avoid overlapping
scene-protected VLM regions and available person/foreground occupancy maps
(maximum mean occupancy 0.05). Small boundary errors are translated back inside
margins. Overflow and collisions retain that caption's baseline.

Resolved line fonts/colors are carried on internal rendered words, using the
same typography measurement adapter for layout and rendering. No new renderer
or transcript/timing ownership is introduced. A caption keeps its position
during speech across cuts; a silent hold ends at the next known cut. Manual
style presets retain their typography overrides.

Individual parse, geometry, missing-font/glyph, renderer, replay-treatment and
repair-treatment failures do not disable other valid captions. Invalid global
direction or replay version/source identity retains the complete baseline.

## Context and budgets

Global coverage uses eight uniform samples plus at most sixteen scene midpoint
samples selected from existing scene cuts, capped at 24 distinct frames. Visual
inference uses groups of four. Observations inherit trusted scene time ranges;
all captions overlapping a scene reuse its observations. Unsampled scenes receive
no invented observation. Timestamp-only evidence is used within 0.5 seconds.
Unstructured multi-frame output cannot be assigned to individual scenes and is
rejected. No visual model is invoked once per caption.

The existing 240-caption budget and batches of eight remain. Each batch receives
neighboring captions, local scene observations, audio cues, and a compact summary
of up to eight previously validated proposals. This is proposal history, not a
claim that those designs have already passed rendering. The model decides rhythm;
no deterministic quiet/hero cycle is imposed.

## Replay and verification

Caches are separated by `creative-plan-2`. Old V1 replay files are rejected.
Accepted treatments and scene observations are saved with the source/timeline
fingerprint. Replay uses no model, validates stored geometry context, and rechecks
fonts, measurement and safety. Determinism assumes the same render configuration,
font files and runtime environment; cross-platform pixel identity is not promised.

Offline validation: 850 tests and 147 subtests passed, with two existing Pillow
`getdata` deprecation warnings. This includes line typography/coverage, alternative
placement, independent safe geometry, scene association and budgets, sequence
history, per-caption fallback, disabled AI, V2 replay and timing. A generated
two-line sample was also visually inspected. Live local-model aesthetic quality
and full real-video inference latency have not been evaluated in this iteration.
