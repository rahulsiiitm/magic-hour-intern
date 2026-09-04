# Automatic Subtitle Style Architecture

## 1. Goal

Extend the current subtitle pipeline so a video can eventually select an appropriate visual treatment without creating a renderer or template per content genre.

The intended separation is:

```text
video
  -> video understanding
  -> content category
  -> visual style family
  -> typography + effects + placement preference
  -> emotion/energy modulation
  -> existing chunking, semantics, placement, layout, rendering, and compositing
```

This document defines the smallest useful taxonomy and the future integration contracts. It does not propose changes to V1/V2/V3 or implementation of classifiers, models, styles, or animation behavior.

## 2. Proposed content taxonomy

Categories describe what the video is doing, not how the subtitles look. Start with eight broad categories and allow a low-confidence result to fall back to `OTHER`.

| Category | Typical examples | Why treatment differs | Likely pacing | Placement considerations |
|---|---|---|---|---|
| `TALKING_HEAD` | Interviews, commentary, personal stories, podcasts | Speech and face are the main content; readability and restraint matter more than spectacle | Conversational, pause-led, medium density | Prefer a stable lower anchor; strongly protect faces and mouth area |
| `EDUCATIONAL` | Tutorials, explainers, lectures, factual breakdowns | Terms, numbers, and logical phrases need hierarchy and longer reading time | Structured, medium to dense | Avoid diagrams, demonstrations, labels, and screen content as well as faces |
| `SOCIAL_ENTERTAINMENT` | Reactions, challenges, memes, creator stories | Benefits from stronger hooks and selective emphasis while remaining readable | Fast, short beats, frequent emphasis | Usually lower/center, but adapt around faces, stickers, and important action |
| `CINEMATIC` | Short films, trailers, travel montage, dramatic narrative | Subtitles should support atmosphere and avoid competing with composition | Variable, often deliberate with longer holds | Prefer composition-safe edge regions; movement should be infrequent and smooth |
| `GAMING` | Gameplay, streams, esports commentary | Busy frames and rapid speech require compact, high-contrast treatment | Fast, bursty, high information rate | Avoid HUD, reticles, face-cam, scoreboards, and central gameplay action |
| `SPORTS` | Highlights, analysis, training clips, live reactions | Motion and score information compete with captions; key moments need fast legibility | Bursty, with commentary peaks and pauses | Avoid athletes, ball/action corridor, clocks, and score graphics |
| `PRODUCT_PROMO` | Product demos, app launches, ads, brand reels | Needs polished hierarchy consistent with product and call-to-action content | Controlled, concise, often beat-synchronized | Avoid product hero area, UI demonstrations, price cards, and brand marks |
| `OTHER` | Mixed, ambiguous, music-heavy, or low-confidence content | Must provide a safe deterministic fallback | Use observed speech timing without assumptions | Stable lower-center preference with existing safety analysis |

These categories should remain multi-purpose. Subcategories should be added only after benchmarks demonstrate a design requirement that cannot be represented by a style family plus metadata.

## 3. Proposed visual style families

Style families are reusable design systems. They define defaults and preferences, not fixed coordinates or per-frame decisions.

| Style family | Primary font direction | Optional emphasis direction | Weight / size | Effects | Keyword emphasis | Base animation | Intensity | Placement preference | Caption density |
|---|---|---|---|---|---|---|---|---|---|
| `CLEAN_EDITORIAL` | Neutral geometric sans | Editorial serif or restrained script accent | Bold; medium-large | Soft shadow, restrained glow | At most one selected hero word | Smooth progressive reveal and subtle scale settle | Low-medium | Stable lower-center; strongly avoid faces | 3-6 words, up to two compact lines |
| `INFORMATIVE` | Highly legible sans | Same family in heavier weight or color | Semibold/bold; medium | Minimal glow, crisp shadow/stroke | Terms, numbers, and contrast cues | Direct reveal with little movement | Low | Lower or side-safe region that avoids instructional content | 4-8 words, phrase-complete where possible |
| `SOCIAL_ENERGETIC` | Bold contemporary sans | Display or script accent used sparingly | Heavy; large | Moderate shadow/glow | Hook, punchline, or one semantic hero | Quick reveal with bounded pop | Medium-high | Lower/center preference with aggressive face avoidance | 2-5 words, short beats |
| `HIGH_ENERGY` | Condensed or compact heavy sans | Heavy display accent | Extra-bold; medium-large | Strong contrast, controlled glow/stroke | Numbers, calls, and peak words | Fast scale/impact transitions | High | Policy-specific safe regions around HUD/action | 2-4 words, rapid turnover |
| `CINEMATIC` | Refined sans or serif | Italic/serif accent | Medium/bold; moderate | Soft shadow, little or no glow | Rare, tonal emphasis | Fade/translate with long smooth easing | Low-medium | Composition-safe lower or upper edge; high movement penalty | 3-7 words, longer holds |
| `POLISHED_PROMO` | Clean brand-compatible sans | Contrasting display or serif accent | Semibold/bold; medium-large | Precise shadow/glow, restrained polish | Product name, benefit, number, or CTA | Controlled reveal with clean entrance | Medium | Avoid product/UI hero region; prefer consistent alignment | 3-6 words, concise claims |

Final font files are deliberately unspecified. The current font registry and bundled pairs should be evaluated before any new font asset is considered.

## 4. Category to style-family mapping

| Content category | Default style family | Notes |
|---|---|---|
| `TALKING_HEAD` | `CLEAN_EDITORIAL` | Current Style V3 is the reference |
| `EDUCATIONAL` | `INFORMATIVE` | Preserve terminology and phrase completeness |
| `SOCIAL_ENTERTAINMENT` | `SOCIAL_ENERGETIC` | Stronger hook treatment, still bounded |
| `CINEMATIC` | `CINEMATIC` | Prefer compositional restraint |
| `GAMING` | `HIGH_ENERGY` | Placement policy must account for HUD and action |
| `SPORTS` | `HIGH_ENERGY` | Shares visual urgency; placement constraints differ |
| `PRODUCT_PROMO` | `POLISHED_PROMO` | Product/brand-safe hierarchy |
| `OTHER` | `CLEAN_EDITORIAL` | Conservative deterministic fallback |

Category and style family must not become one-to-one implementations. `GAMING` and `SPORTS`, for example, can share typography and animation while using different placement preferences.

## 5. Emotion and energy metadata

Emotion is a separate continuous axis, not a genre or style family. A future profiler may emit normalized values with confidence and provenance:

```text
energy:               0.0 .. 1.0
emotional_intensity:  0.0 .. 1.0
valence:              0.0 .. 1.0
seriousness:          0.0 .. 1.0
pacing:               0.0 .. 1.0
```

The initial representation should be video-level. Caption- or segment-level values should be introduced only when temporal evaluation exists. Missing or low-confidence values should produce neutral modulation.

Future bounded effects:

| Metadata | May influence | Must not directly control |
|---|---|---|
| Energy | Reveal/entrance duration and transition speed | Font family or placement coordinates |
| Emotional intensity | Scale delta, glow intensity, emphasis strength | Semantic hero-word identity |
| Valence | Small palette or easing variation within a family | Content category |
| Seriousness | Reduced scale/glow and smoother transitions | Layout geometry |
| Pacing | Animation duration caps and caption-density preference | Word timestamps or transcription |

All modulation should be clamped by the selected style family. It must never move word onset times, destabilize reserved geometry, or reduce legibility.

## 6. Placement responsibility

The style family supplies preference and safety policy. Frame analysis and the placement planner choose the actual safe rectangle.

```text
Style family preference:
  prefer lower-center
  strongly avoid faces
  penalize movement

Frame analysis:
  lower-center is blocked
  upper-right is the safest eligible region

Placement result:
  use upper-right for the affected segment
```

A future placement preference may include preferred anchors, forbidden-content types, movement penalty, and avoidance strength. It must not contain per-frame coordinates. Existing person, protected-head, foreground, clutter, motion, safe-zone, and hysteresis scoring remains the authority for actual location.

## 7. Future pipeline flow

```text
Input video
  -> video metadata and transcription
  -> VideoProfiler
  -> VideoProfile {category evidence, continuous metadata, confidence}
  -> StyleSelector {user override > confident selection > safe fallback}
  -> StyleProfile {typography, effects, density, placement preference}
  -> caption chunking
  -> caption semantic analysis
  -> base AnimationPolicy
  -> EmotionModulator (bounded parameter adjustment)
  -> current frame analysis and placement planning
  -> current layout-state generation
  -> current rendering and compositing
  -> output video
```

The profiler should eventually reuse decoded/sampled frame data where practical, but sharing a frame cache is an optimization, not a first implementation requirement.

## 8. Current insertion points

These are future contracts, not proposed classes for the current codebase.

| Component | Input | Output | Current integration owner |
|---|---|---|---|
| `VideoProfile` | Constructed profiler evidence | Immutable video-level category probabilities, confidence, energy metadata, and evidence provenance | `pipeline.py` owns and passes it; it should not live in `vision.py` |
| `VideoProfiler` | Input path, `VideoInfo`, optional transcript summary, optional sampled visual/audio evidence | `VideoProfile` | Called by `pipeline.py` after probing/transcription and before automatic style selection |
| `StyleSelector` | `VideoProfile`, platform constraints, user override | Selected category, style-family key, and selection reason/confidence | Called by `pipeline.py`; explicit user choice must win |
| `StyleProfile` | Style-family definition plus supported user overrides | Resolved declarative typography, effects, density, and placement preferences | Resolved by `styles.py`/`style_resolver.py`, then consumed by existing stages |
| `AnimationPolicy` | Resolved style profile, caption timing, and semantic annotations | Bounded reveal/entrance durations, scale deltas, glow and easing parameters | Constructed before `LayoutEngine`; consumed by `layout.py` and `renderer.py` |
| `EmotionModulator` | Base animation policy plus continuous metadata and confidence | A clamped animation policy with provenance | Invoked by `pipeline.py` after style selection and before layout generation |

Introducing these contracts will require moving automatic style resolution later than its current first step in `run_pipeline`. That change should happen only when a profiler exists and has regression coverage.

## 9. Reusable existing components

| Subsystem | Existing code | Recommendation |
|---|---|---|
| Transcription | `transcriber.py`, `transcript_align.py`, `speech_alignment.py` | **REUSE AS-IS** |
| Chunking | `caption_chunker.py`, `caption_chunker_v2.py`, `chunking_rules.py` | **SMALL ADAPTATION** to accept density targets; preserve algorithms |
| Semantic emphasis | `caption_analysis.py`, `semantic_rules.py` | **SMALL ADAPTATION** to expose style-neutral scores consistently |
| Placement | `vision.py`, `placement.py` | **SMALL ADAPTATION** to accept a placement preference; keep spatial analysis independent of semantic understanding |
| Typography | `typography.py`, declarative definitions in `styles.py` | **REUSE AS-IS** initially; existing font registry and pairs are suitable extension points |
| Glow/effects | `StyleConfig`, V3 values in `styles.py`, drawing in `renderer.py` | **SMALL ADAPTATION** so a resolved profile supplies parameters |
| Animation | State generation and timing helpers in `layout.py` | **FUTURE REFACTOR** into a policy only after behavior tests cover the extraction |
| Rendering | `renderer.py` | **REUSE AS-IS**; it should continue consuming resolved states and style values |
| Compositing | `compositor.py`, `occlusion.py` | **REUSE AS-IS**; selection remains downstream of placement |
| Content understanding | No current semantic video profiler | **NEW COMPONENT**, introduced last and kept separate from spatial vision |

## 10. Current Style V3 mapping

Style V3 is the first reference for `CLEAN_EDITORIAL`, primarily mapped from `TALKING_HEAD`. It has a restrained base with a recognizable script accent, so it can also inform a future `SOCIAL_ENERGETIC` family without being changed.

Current characteristics:

- **Font pair:** Montserrat Bold primary plus Allura Regular highlight (`veed_script`). The pair uses primary scale `1.0`, highlight pair scale `1.375`, Allura optical compensation `1.20`, and a V3 highlight multiplier of `1.12`.
- **Font sizing:** `6.0%` of frame height in landscape and `4.3%` in portrait, capped by an explicit configured size.
- **Typography:** white text, negative primary tracking (`-0.025em`), zero highlight tracking, `0.90` word-spacing factor, and compact `0.16` line gap.
- **Emphasis:** at most one V3 hero word per caption; the first word receives the opening highlight. Semantic analysis selects candidates before typography assigns the highlight role.
- **Effects:** no outline; black shadow with `0.04` font-size offset, `0.06` blur ratio, and alpha `155`; white glow uses alpha `55` for primary text and `75` for highlights with `0.08` blur ratio.
- **Animation:** progressive speech-anchored reveal; `30 ms` perceptual offset, `130 ms` configured reveal delay, `120 ms` primary reveal, `160 ms` highlighted reveal, `200 ms` caption entrance, and bounded initial scales of `0.98`, `0.97`, and `0.96`. Opening picture fade is `600 ms`.
- **Chunking:** current chunker with phrase polish and line-limit fitting; optional phrase-aware dynamic-programming chunker. V3 uses at most two lines and limits landscape caption width to `42%` of the frame.
- **Placement:** smart adaptive placement is forced. Bottom-center remains the stable baseline, while interior and edge candidates are evaluated using person, protected-head, foreground, clutter, motion, clearance, safe-zone, scene-cut, and movement signals. Placement stays stable within a segment and behind-subject compositing is disabled for V3.
- **Rendering:** existing layout states and renderer are used; V3 output is composed at a constant frame rate of at least 30 fps.

These values are a regression baseline, not universal defaults for every future family.

## 11. Recommended implementation order

1. Define and test data contracts for `VideoProfile`, selection result, `StyleProfile`, placement preference, and `AnimationPolicy`; keep all defaults equivalent to V3/baseline behavior.
2. Add an explicit, deterministic category/style-family input for development and evaluation before building automatic classification.
3. Adapt style resolution to consume one style profile while retaining V1/V2/V3 compatibility wrappers.
4. Allow chunking and placement to consume resolved density and placement preferences without knowing the category name.
5. Extract a bounded animation policy from existing layout timing only after state/hash regression coverage is expanded.
6. Add rule-based or metadata-based profile selection and measure selection quality on a labeled video set.
7. Add learned/VLM profiling only if the labeled evaluation shows that deterministic evidence is insufficient.
8. Add emotion modulation last, after animation-policy behavior and safety bounds are stable.

Each step should ship behind explicit configuration and preserve the current Style V3 benchmark until a deliberate visual change is approved.

## 12. Things intentionally postponed

- Category enums and production data models.
- Genre, emotion, energy, audio, or VLM classifiers.
- Model/provider selection and new ML dependencies.
- Segment-level category or emotion changes.
- Final font assets, palettes, and style-family presets.
- New render paths or one renderer per category.
- Animation extraction from `layout.py`.
- Placement-engine changes, HUD/object-specific detectors, or semantic scene understanding.
- Shared video-frame caches and profiler performance optimization.
- CLI/API changes and automatic-style flags.
- Changes to V1, V2, V3, tests, or benchmark artifacts.
