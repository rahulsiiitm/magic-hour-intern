# Automatic Subtitle Style Architecture

> [!NOTE]
> **HISTORICAL FOUNDATION / DAY 4 & V2 SPECIFICATION**  
> This document details the early automatic classification and category routing experiments.  
> **Canonical Target Architecture:** See [docs/CREATIVE_ENGINE_ARCHITECTURE.md](CREATIVE_ENGINE_ARCHITECTURE.md).  
> **Current Subsystem Contract:** See [docs/SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md).

## 1. Goal

Extend the current subtitle pipeline so a video can eventually select an appropriate visual treatment without creating a renderer or template per content genre. The universal/base subtitle behavior must remain good enough for any video; automatic styling should apply bounded category and emotion adjustments on top of it.

The implemented V2 profile separation is:

```text
video
  |-> transcript semantics -> primary format/category -> template/typography
  |-> representative frames -> presentation -> placement behavior
  |-> visual measurements + tone -> registered palette
  `-> compatible semantic + presentation evidence -> podcast treatment
  -> emotion/energy modulation
  -> resolved typography + effects + safe PlacementPolicy
  -> spatial analysis only when the policy is adaptive
  -> existing chunking, semantics, placement, layout, rendering, and compositing
```

This document defines the smallest useful taxonomy and the integration contracts. V1/V2/V3 rendering remains the reference; the deterministic transcript baseline is implemented, while external visual/semantic classifiers and new animation behavior remain planned.

### Automatic integration status — IMPLEMENTED

- `--auto-classify-content` now selects V3 when no explicit renderer style is
  supplied; an explicit `--style` remains authoritative.
- `style_selector.py` resolves the fused or manual category to the existing
  `StyleProfile`. The profile references an existing compatible V3 preset and
  composition policy where available; gaming retains its category font profile
  because no matching gaming preset exists.
- `run_pipeline()` passes the resolved typography/effects/animation style and
  optional composition policy into the existing layout and rendering path.
- Manual category selection skips both classifiers. Low-confidence and UNKNOWN
  fusion results resolve to the conservative `OTHER` profile.
- Automatic runs report both classifier results, the final category, concrete
  fonts, style family/profile, composition, placement, and renderer version.
- Classification models, weights, thresholds, vocabularies, fusion formulas,
  chunking, caption timing, and renderer category independence are unchanged.

### Day 4 status — IMPLEMENTED

- `style_profiles.py` defines `ContentCategory`, `StyleFamily`, `PlacementPolicyType`, frozen `StyleProfile`, and the pure `resolve_style_profile` function.
- Every valid category resolves to a deterministic family/font profile; `OTHER`
  remains the conservative `CLEAN_EDITORIAL` fallback. All profiles retain
  `BOTTOM_CENTER_SAFE` as their safe placement fallback; invalid strings raise
  `ValueError`.
- Optional `PipelineConfig.content_category` accepts an enum or its lowercase hyphenated value. CLI equivalent: `--content-category product-tech`. Omission preserves the existing flow.
- Category routing uses `bottom-center-safe` as the fixed fallback and may enable
  the existing smart-placement path for profiles that prefer it when dependencies
  are available. Explicit position and smart-placement choices remain authoritative;
  caller configuration is not mutated.
- When automatic classification is disabled, typography/animation still follow
  the explicitly selected renderer style. Automatic classification with no
  explicit style selects V3 and applies the profile's compatible preset.
- Direct `POLISHED_PROMO` typography resolves through `GEOMETRIC_TECH` to Space
  Grotesk Medium/Bold; the automatic `tech-premium` preset uses Space Grotesk
  Medium with Rajdhani Bold. Automatic `clean-editorial` uses Inter Medium with
  Playfair Display Bold. Both reuse existing layout, renderer, and hero selection.

**PLANNED:** All other placement policies are contract values only. Emotion/energy modulation, visual overrides for the other families, and the fuller pipeline described below remain future work.

### Content understanding

```text
VIDEO
  -> VideoGenre
  -> ContentCategory
  -> StyleFamily
  -> FontCategory
  -> PlacementPolicy
```

`VideoGenre` now describes semantic meaning only. `PresentationFormat` describes
observable visual structure such as interview, talking head, B-roll, action, or
screen recording. `ContentStyleProfile` schema version 2 preserves both. The
template resolver consumes semantic format, placement behavior consumes
presentation, and the palette resolver consumes bounded tone and visual
character. None of these classifiers emits fonts, colors, coordinates, or raw
renderer parameters.

| Capability | Status |
|---|---|
| Heuristic transcript classification | **IMPLEMENTED** |
| Semantic transcript classification | **IMPLEMENTED (optional local MiniLM adapter)** |
| Hybrid transcript signal | **IMPLEMENTED** |
| Classification benchmark | **IMPLEMENTED** |
| Visual classifier interface | **IMPLEMENTED** |
| Deterministic frame timestamps | **IMPLEMENTED** |
| Genre/category mapping | **IMPLEMENTED** |
| Deterministic fusion and confidence fallback | **IMPLEMENTED** |
| Manual category override | **IMPLEMENTED** |
| External semantic LLM | **PLANNED** |
| Representative frame extraction and contact-sheet tooling | **IMPLEMENTED** |
| Local-only CLIP visual adapter | **IMPLEMENTED and exercised with the cached checkpoint** |
| Transcript + visual category-aware fusion | **IMPLEMENTED** |
| Real-video benchmark | **IMPLEMENTED** |
| Advanced VLM | **PLANNED** |
| Emotion / energy analysis | **PLANNED** |
| Word-level acoustic + semantic prominence | **IMPLEMENTED AND WIRED (development weights)** |

The speech layer lives in `src/speech/`. `prominence.py`
produces bounded per-word component scores and a restrained selection flag.
The Creative Director may consume that flag as emphasis evidence, but the
speech layer cannot choose fonts, colors, placement, or renderer parameters.
The eight-video development run passes all structural wiring invariants across
1,568 scored words. Perceptual word-choice quality still needs human labels.

Automatic classification is opt-in through `--auto-classify-content`. It reuses
the normalized Whisper transcript and never performs a second transcription.
The manual `--content-category` value always wins and skips classification.
Below the default `0.60` confidence threshold, resolution returns
`VideoGenre.UNKNOWN` and `ContentCategory.OTHER`. The production visual
classifier uses a local-only CLIP adapter to rank the eight style-relevant
content categories. Missing weights or decode/inference failures return UNKNOWN
with diagnostic evidence. No checkpoint is downloaded.

```text
VIDEO
  |-- transcript -> semantic format/category ----------------> template
  |-- 1–5 representative frames -> visual presentation ------> placement
  |-- tone + measured lighting/contrast ----------------------> palette
  `-- compatible semantic/presentation evidence -------------> podcast policy
```

OpenCV seeks near 5–95% of the video and returns RGB Pillow images bounded to
512 pixels per side. Short clips may yield fewer unique frames. The optional
debug contact sheet is a deterministic three-column grid of 256-pixel cells,
with aspect ratios preserved. CLIP uses individual images and ranks three
observable prototypes for each style category before averaging across time.
The returned visual genre remains a compatibility representative and is mapped
to `PresentationFormat`; it no longer overrides an accepted transcript semantic
format. Scores and thresholds are uncalibrated. Fusion remains in diagnostics
and as a fallback when transcript semantics abstain. Cross-axis routing is
explicit in pipeline diagnostics as `semantic_category` and `layout_category`.

Run `python scripts/evaluate_production_profiles.py --output <path>` to execute
the labelled development-video matrix. The report scores semantic format,
category, presentation, visual character, tone, and speaker mode independently.
Speaker mode is expected to remain UNKNOWN until diarization is integrated.

Run `python scripts/evaluate_visual_classification.py --debug-dir outputs/classification_debug`
for the local video manifest. Paths are resolved relative to the manifest;
missing/invalid videos are reported and excluded from the denominator. ASR uses
cached small.en on CPU only; classification overhead excludes transcription.
On the 31 locally available manifest videos, the category classifier scored
23/31 (74.2%): 18/26 development and 5/5 historical holdout, with no skipped
inputs. The historical holdout has already been inspected and is not a sealed
generalization test. Remaining errors cluster around talking-head versus
explainer and social comedy versus cinematic footage. Emotion/energy remain
planned.

Transcript modes are selected with `--content-classifier heuristic|semantic|hybrid`.
`heuristic` remains the default. The semantic implementation ranks concise genre
descriptions with the CPU-capable `sentence-transformers/all-MiniLM-L6-v2`
checkpoint through the repository's existing Transformers/PyTorch dependencies.
It loads local cached files only, so a missing checkpoint produces `UNKNOWN` or
the configured heuristic fallback instead of starting a download. Hybrid mode
weights semantic evidence at `0.75` and heuristic evidence at `0.25`, rewards
agreement, and penalizes cross-category disagreement.

Long transcripts use deterministic beginning/middle/end word sampling before
semantic inference. Current `confidence` fields are bounded classifier scores
used for ranking and thresholds. They are **not calibrated probabilities** and
must not be interpreted as real-world likelihood percentages. The development
benchmark at `benchmarks/content_classification_manifest.json` compares all
three transcript modes on the same labeled examples.

### Typography architecture

```text
ContentCategory
  -> StyleFamily
  -> FontCategory
  -> FontProfile
  -> resolved StyleConfig
  -> existing renderer
```

`FontCategory` is a semantic typography personality; it never names a font file.
`FontProfile` is an immutable, concrete body/hero configuration backed by bundled
font assets. Each category owns an ordered tuple of profiles, leaving room for
multiple installed families while retaining deterministic first-available
selection. Missing profiles or assets fall back to `EDITORIAL_SANS`.

| Capability | Status |
|---|---|
| 18-category font taxonomy | **IMPLEMENTED** |
| Font profile registry and resolver | **IMPLEMENTED** |
| Existing-font profiles | **IMPLEMENTED** |
| Curated ten-family font asset library | **IMPLEMENTED** |
| Energy-aware font selection | **PLANNED** |
| Emotion-aware font selection | **PLANNED** |
| Automatic font selection | **IMPLEMENTED (opt-in automatic V3 path)** |

All 18 semantic categories now have concrete profiles backed by bundled OFL
assets. Category-less V3 remains on its legacy Montserrat Bold + Allura pair.

| Style family | Default font category |
|---|---|
| `CLEAN_EDITORIAL` | `EDITORIAL_SANS` |
| `INFORMATIVE` | `CLEAN_UI_SANS` |
| `SOCIAL_ENERGETIC` | `CREATOR_SOCIAL` |
| `HIGH_ENERGY` | `BOLD_DISPLAY_SANS` |
| `CINEMATIC` | `CINEMATIC_SERIF` |
| `POLISHED_PROMO` | `GEOMETRIC_TECH` |

Current deterministic font profiles:

| Font category | Body / hero |
|---|---|
| `GEOMETRIC_TECH` | Space Grotesk Medium / Bold |
| `MODERN_GROTESK` | Manrope Medium / ExtraBold |
| `CLEAN_UI_SANS` | Inter Medium / Bold |
| `HUMANIST_SANS` | Manrope Medium / ExtraBold |
| `EDITORIAL_SANS` | Montserrat Bold / Allura Regular |
| `BOLD_DISPLAY_SANS` | Poppins SemiBold / Anton Regular |
| `CONDENSED_DISPLAY` | Barlow Condensed SemiBold / Bold |
| `HEAVY_IMPACT` | Poppins SemiBold / Anton Regular |
| `FUTURISTIC_DISPLAY` | Rajdhani SemiBold / Bold |
| `SPORT_DISPLAY` | Barlow Condensed SemiBold / Bold |
| `ELEGANT_SERIF` | Cormorant Garamond SemiBold / Bold |
| `EDITORIAL_SERIF` | Cormorant Garamond SemiBold / Playfair Display Bold |
| `CINEMATIC_SERIF` | Cormorant Garamond SemiBold / Bold |
| `LUXURY_DISPLAY` | Playfair Display SemiBold / Bold |
| `HANDWRITTEN_ACCENT` | Manrope Medium / Caveat Bold |
| `SCRIPT_ELEGANT` | Manrope Medium / Allura Regular |
| `PLAYFUL_ROUNDED` | Poppins SemiBold / ExtraBold |
| `CREATOR_SOCIAL` | Poppins SemiBold / ExtraBold |

## 2. Initial content taxonomy

Categories describe what the video is doing, not how the subtitles look or how the speaker feels. The initial top-level taxonomy contains exactly these nine categories:

| Category | Typical examples | Subtitle treatment rationale | Likely pacing | Placement considerations |
|---|---|---|---|---|
| `PODCAST_INTERVIEW` | Podcasts, interviews, conversational clips, multi-person discussions, long-form excerpts | Discussion benefits from stable, highly readable captions, restrained motion, moderately long phrases, and low visual churn. Speaker-aware behavior may be added later. | Conversational and pause-led; generally longer phrases | Use `BOTTOM_CENTER_SAFE` initially; a speaker-aware policy may be evaluated later |
| `TALKING_HEAD` | Solo creators, commentary, advice, personal storytelling, business/finance content, direct-to-camera explanations | Conversational editorial treatment can use moderate keyword emphasis and controlled animation without competing with the speaker. | Medium pacing with natural spoken beats | Use `BOTTOM_CENTER_SAFE` initially; consider `FACE_AWARE` later only if evaluation justifies it |
| `EDUCATIONAL_TUTORIAL` | Tutorials, coding, science explainers, lectures, technical education, how-to and instructional videos | Clarity, complete semantic phrases, and important-term emphasis matter more than motion or spectacle. | Structured, medium to dense; usually longer phrases | Use the base initially; a future `CONTENT_AWARE` policy may protect diagrams, labels, demonstrations, and screen content |
| `PRODUCT_TECH` | Product reviews, unboxings, gadget videos, device demonstrations, software showcases, feature videos, technical promotions | Product names, features, and specifications need polished hierarchy, modern technical character, controlled motion, and coherent groups. | Controlled medium pacing; slightly longer caption groups | Use the base initially; a future `CONTENT_AWARE` or product-aware configuration may protect the product, UI, specifications, and brand marks |
| `SOCIAL_ENTERTAINMENT` | Comedy, reactions, casual vlogs, memes, challenges, lifestyle clips, general short-form entertainment | Hooks and punchlines can support more expressive emphasis, stronger animation, shorter beats, and greater visual energy. | Fast with frequent emphasis | Use the base initially; a moderately adaptive policy may be evaluated later |
| `GAMING_STREAM` | Gameplay, gaming commentary, livestream clips, esports, streamer reactions | Busy scenes and rapid commentary favor punchy emphasis, short beats, faster animation, and frequent high-value keyword emphasis. | Fast, bursty, and high-energy | Use the base initially; a future `CONTENT_AWARE` or HUD-aware configuration may protect gameplay, face-cam, reticle, and scoreboard regions |
| `SPORTS` | Highlights, commentary, analysis, athlete content, training, sports storytelling | Motion-heavy footage needs strong, quickly legible emphasis, but generally more control than gaming content. | Dynamic and bursty with commentary peaks | Use the base initially; a future `ACTION_AWARE` policy may protect athletes, action corridors, clocks, and score graphics |
| `CINEMATIC_STORY` | Storytelling, documentary, travel, emotional narrative, cinematic B-roll, motivational edits | Elegant, restrained subtitles should preserve atmosphere, support longer dwell, and avoid competing with composition. | Deliberate or variable; generally slower animation | Use the base initially; a future `COMPOSITION_AWARE` policy may select composition-safe regions with a high movement penalty |
| `OTHER` | Low-confidence, mixed, ambiguous, or unmatched content | Provides a safe fallback without aggressive category-specific assumptions. | Follow observed speech timing and universal readability rules | Use fixed `BOTTOM_CENTER_SAFE` without spatial analysis |

The current ASUS Zephyrus product-demonstration video is an example of `PRODUCT_TECH`.

### Taxonomy rules

1. These are content categories, not emotion classes. `HAPPY`, `SAD`, `ANGRY`, `EXCITED`, and `SERIOUS` must not become top-level content categories.
2. Emotion remains a separate continuous axis represented by metadata such as `energy`, `emotional_intensity`, `valence`, `seriousness`, and `pacing`.
3. Format is separate from content category where useful. `SHORT_FORM`, `LONG_FORM`, and `LIVESTREAM` should be format metadata rather than top-level content categories unless future evidence shows that a format requires a distinct treatment independent of content.
4. Do not create excessive top-level categories. Finance commentary, coding tutorial, tech review, travel vlog, documentary interview, and product unboxing remain subgenres or metadata.
5. Split a top-level category only when the distinction is likely to change typography, animation, chunking, emphasis, placement, caption stability, or another material subtitle-design behavior. Semantic differences that do not change treatment remain subgenres.

### Subgenres

Subgenres may be introduced later without changing the top-level taxonomy or creating implementation enums now.

| Top-level category | Example subgenres |
|---|---|
| `PODCAST_INTERVIEW` | podcast, interview, panel discussion |
| `TALKING_HEAD` | finance commentary, self-improvement, personal story, news commentary |
| `EDUCATIONAL_TUTORIAL` | coding, science, lecture, how-to |
| `PRODUCT_TECH` | unboxing, gadget review, software demo, product showcase |
| `SOCIAL_ENTERTAINMENT` | comedy, reaction, vlog, meme/challenge |
| `GAMING_STREAM` | gameplay, livestream, esports |
| `SPORTS` | highlights, analysis, training |
| `CINEMATIC_STORY` | documentary, travel, motivational, narrative storytelling |
| `OTHER` | none required; retain the universal fallback |

For example:

```text
category = PRODUCT_TECH
subgenre = laptop_unboxing

category = EDUCATIONAL_TUTORIAL
subgenre = coding
```

### Classification confidence

Future automatic selection must degrade conservatively:

| Confidence | Behavior |
|---|---|
| High | Apply the category-specific overrides within their defined bounds |
| Medium | Apply only conservative or mild category overrides |
| Low | Resolve to `OTHER` and use universal/base behavior |

The implemented fusion applies this conservative rule with a default `0.60` threshold; more granular high/medium policy behavior remains planned.

## 3. Proposed visual style families

Style families are reusable design systems. They define defaults and preferences, not fixed coordinates or per-frame decisions.

| Style family | Primary font direction | Optional emphasis direction | Weight / size | Effects | Keyword emphasis | Base animation | Intensity | Placement preference | Caption density |
|---|---|---|---|---|---|---|---|---|---|
| `CLEAN_EDITORIAL` | Neutral geometric sans | Editorial serif or restrained script accent | Bold; medium-large | Soft shadow, restrained glow | At most one selected hero word | Smooth progressive reveal and subtle scale settle | Low-medium | Stable lower-center; strongly avoid faces | 3-6 words, up to two compact lines |
| `INFORMATIVE` | Highly legible sans | Same family in heavier weight or color | Semibold/bold; medium | Minimal glow, crisp shadow/stroke | Terms, numbers, and contrast cues | Direct reveal with little movement | Low | Lower or side-safe region that avoids instructional content | 4-8 words, phrase-complete where possible |
| `SOCIAL_ENERGETIC` | Bold contemporary sans | Display or script accent used sparingly | Heavy; large | Moderate shadow/glow | Hook, punchline, or one semantic hero | Quick reveal with bounded pop | Medium-high | Lower/center preference with aggressive face avoidance | 2-5 words, short beats |
| `HIGH_ENERGY` | Condensed or compact heavy sans | Heavy display accent | Extra-bold; medium-large | Strong contrast, controlled glow/stroke | Numbers, calls, and peak words | Fast scale/impact transitions | High | Policy-specific safe regions around HUD/action | 2-4 words, rapid turnover |
| `CINEMATIC` | Refined sans or serif | Italic/serif accent | Medium/bold; moderate | Soft shadow, little or no glow | Rare, tonal emphasis | Fade/translate with long smooth easing | Low-medium | Composition-safe lower or upper edge; high movement penalty | 3-7 words, longer holds |
| `POLISHED_PROMO` **IMPLEMENTED V1** | Space Grotesk Medium | Space Grotesk Bold | Bold hero at ~1.10x | Existing shadow plus modestly stronger hero glow | Existing single semantic hero | Existing controlled V3 reveal | Medium | `BOTTOM_CENTER_SAFE` | Existing V3 density |

Final font files are deliberately unspecified. The current font registry and bundled pairs should be evaluated before any new font asset is considered.

### Base-first resolution

The future system must resolve style in this order:

```text
UNIVERSAL BASE STYLE
  -> CATEGORY OVERRIDES
  -> EMOTION / ENERGY MODULATION
  -> RESOLVED STYLE
```

Conceptually:

```text
resolved_style = base_style + category_overrides + emotion_modifiers
```

The universal base must already produce readable, stable captions for any video. A category modifies that base rather than replacing the pipeline, and missing or uncertain classification naturally falls back to the base through `OTHER`.

Placement follows the same fallback principle but resolves as a policy:

```text
BASE
  -> BOTTOM_CENTER_SAFE

CATEGORY
  -> optional PlacementPolicy override

PlacementPolicy
  -> STATIC or ADAPTIVE
```

`BOTTOM_CENTER_SAFE` is the universal future base policy. It is a fixed, readable lower-center safe anchor, is `STATIC`, and does not require spatial video analysis. Category overrides may select or configure another placement policy later, but they must never select coordinates.

Category overrides may eventually influence:

- typography direction and emphasis treatment;
- caption chunking preferences, stability, and readability thresholds;
- animation family and bounded intensity;
- placement preferences, but not coordinates;
- glow/effects strength.

Category logic must not create separate renderers, directly choose coordinates, classify emotion, rewrite transcript semantics, or bypass the universal pipeline.

## 4. Initial style character mapping

This table describes direction only. It does not define final fonts, animation values, or implementation classes.

| Content category | Initial style character |
|---|---|
| `PODCAST_INTERVIEW` | Calm / stable / readable |
| `TALKING_HEAD` | Conversational / editorial |
| `EDUCATIONAL_TUTORIAL` | Informative / clarity-first |
| `PRODUCT_TECH` | Polished / technical |
| `SOCIAL_ENTERTAINMENT` | Energetic / expressive |
| `GAMING_STREAM` | High-energy / punchy |
| `SPORTS` | Dynamic / strong |
| `CINEMATIC_STORY` | Elegant / restrained |
| `OTHER` | Universal base |

Category and style family must not become one-to-one implementations. `GAMING_STREAM` and `SPORTS`, for example, may share typography or animation character while retaining different placement preferences. Several categories may resolve to the same future style family with different bounded overrides.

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

The future universal base uses `BOTTOM_CENTER_SAFE`: one fixed lower-center safe anchor throughout the video. This stable default favors readability and predictable eye movement and does not require person detection, clutter scoring, or other spatial analysis.

A category may optionally select or configure a `PlacementPolicy`. Categories must never directly choose coordinates. The policy owns placement intent; layout or the adaptive placement engine owns actual geometry.

| Policy type | Behavior | Spatial analysis required? |
|---|---|---|
| `STATIC` | Use a predefined safe anchor through existing layout geometry | No |
| `ADAPTIVE` | Use spatial evidence and placement scoring to choose an eligible location | Yes |

Suggested future policy families are intentionally limited to:

| Policy family | Type | Intended responsibility |
|---|---|---|
| `BOTTOM_CENTER_SAFE` | `STATIC` | Universal fixed lower-center safe anchor |
| `FACE_AWARE` | `ADAPTIVE` | Avoid important face and mouth regions |
| `CONTENT_AWARE` | `ADAPTIVE` | Avoid diagrams, UI, products, HUD, or other protected content |
| `ACTION_AWARE` | `ADAPTIVE` | Avoid important motion and action corridors |
| `COMPOSITION_AWARE` | `ADAPTIVE` | Respect negative space and cinematic composition |

These are design directions, not implementation classes or completed policies. A future adaptive policy may configure preferred anchors, protected-content types, movement penalty, and avoidance strength, but it still must not contain per-frame coordinates. Existing person, protected-head, foreground, clutter, motion, safe-zone, and hysteresis scoring remains reusable for adaptive policies.

### Category placement direction

| Category | Initial/future direction |
|---|---|
| `PODCAST_INTERVIEW` | `BOTTOM_CENTER_SAFE` initially |
| `TALKING_HEAD` | `BOTTOM_CENTER_SAFE` initially; `FACE_AWARE` later if justified |
| `EDUCATIONAL_TUTORIAL` | `CONTENT_AWARE` later |
| `PRODUCT_TECH` | `CONTENT_AWARE` or product-aware configuration later |
| `SOCIAL_ENTERTAINMENT` | Moderately adaptive policy later |
| `GAMING_STREAM` | `CONTENT_AWARE` or HUD-aware configuration later |
| `SPORTS` | `ACTION_AWARE` later |
| `CINEMATIC_STORY` | `COMPOSITION_AWARE` later |
| `OTHER` | `BOTTOM_CENTER_SAFE` |

Until a category override is implemented and selected with sufficient confidence, every category falls back to `BOTTOM_CENTER_SAFE`.

### Current V3 versus future universal base

These behaviors must remain distinct in design and regression documentation:

| Scope | Placement behavior |
|---|---|
| **Current Style V3 behavior** | Uses existing adaptive placement when smart placement is enabled; the current code does not force it. With no category, this behavior remains unchanged. |
| **Manual category base (IMPLEMENTED)** | Uses static `BOTTOM_CENTER_SAFE` without spatial analysis. Future adaptive policy values are not implemented. |

This architecture decision does not rename or redefine current Style V3.

## 7. Future pipeline flow

```text
Input video
  -> video metadata and transcription
  -> VideoProfiler
  -> VideoProfile {category evidence, format/subgenre metadata, confidence}
  -> StyleSelector {user override > confident selection > OTHER fallback}
  -> universal base StyleProfile
  -> bounded category overrides
  -> EmotionModulator {continuous energy/emotion metadata}
  -> resolved StyleProfile {typography, effects, density}
  -> resolve PlacementPolicy {base BOTTOM_CENTER_SAFE + optional category override}
  -> if STATIC: skip spatial analysis
  -> if ADAPTIVE: run required spatial analysis
  -> caption chunking
  -> caption semantic analysis
  -> base AnimationPolicy
  -> resolve placement {predefined safe anchor or adaptive placement plan}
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
| `StyleSelector` | `VideoProfile`, platform constraints, universal base, user override | Selected category, bounded override set, optional placement-policy override, and selection reason/confidence; low confidence resolves to `OTHER` | Called by `pipeline.py`; explicit user choice must win |
| `StyleProfile` | Universal base plus supported category, emotion, and user overrides | Resolved declarative typography, effects, density, and readability values | Resolved by `styles.py`/`style_resolver.py`, then consumed by existing stages |
| `PlacementPolicy` | Universal `BOTTOM_CENTER_SAFE` base plus an optional category override | `STATIC` safe-anchor configuration or `ADAPTIVE` placement constraints; never coordinates | Resolved by `pipeline.py` before deciding whether to invoke `vision.py` and `placement.py` |
| `AnimationPolicy` | Resolved style profile, caption timing, and semantic annotations | Bounded reveal/entrance durations, scale deltas, glow and easing parameters | Constructed before `LayoutEngine`; consumed by `layout.py` and `renderer.py` |
| `EmotionModulator` | Base animation policy plus continuous metadata and confidence | A clamped animation policy with provenance | Invoked by `pipeline.py` after style selection and before layout generation |

Introducing these contracts will require moving automatic style resolution later than its current first step in `run_pipeline`. That change should happen only when a profiler exists and has regression coverage.

## 9. Reusable existing components

| Subsystem | Existing code | Recommendation |
|---|---|---|
| Speech analysis | `speech/transcription.py`, `speech/alignment.py`, `speech/prosody.py`, `speech/prominence.py` | **IMPLEMENTED** |
| Chunking | `caption_chunker.py`, `caption_chunker_v2.py`, `chunking_rules.py` | **SMALL ADAPTATION** to accept density targets; preserve algorithms |
| Semantic emphasis | `caption_analysis.py`, `semantic_rules.py` | **SMALL ADAPTATION** to expose style-neutral scores consistently |
| Placement | Fixed layout anchors in `layout.py`; adaptive analysis in `vision.py` and `placement.py` | **SMALL ADAPTATION** to resolve a policy first: reuse fixed geometry for `STATIC`, invoke existing spatial analysis only for `ADAPTIVE` |
| Typography | `typography.py`, declarative definitions in `styles.py` | **REUSE AS-IS** initially; existing font registry and pairs are suitable extension points |
| Glow/effects | `StyleConfig`, V3 values in `styles.py`, drawing in `renderer.py` | **SMALL ADAPTATION** so a resolved profile supplies parameters |
| Animation | State generation and timing helpers in `layout.py` | **FUTURE REFACTOR** into a policy only after behavior tests cover the extraction |
| Rendering | `renderer.py` | **REUSE AS-IS**; it should continue consuming resolved states and style values |
| Compositing | `compositor.py`, `occlusion.py` | **REUSE AS-IS**; selection remains downstream of placement |
| Content understanding | No current semantic video profiler | **NEW COMPONENT**, introduced last and kept separate from spatial vision |

## 10. Current Style V3 mapping

Style V3 is closest to the future `TALKING_HEAD` base/reference behavior and remains the first reference for the `CLEAN_EDITORIAL` direction. The ASUS Zephyrus example is `PRODUCT_TECH`, which would eventually apply polished technical overrides to the universal base. Current V3 must not be renamed or modified as part of this design work.

Current characteristics:

- **Font pair:** Montserrat Bold primary plus Allura Regular highlight (`veed_script`). The pair uses primary scale `1.0`, highlight pair scale `1.375`, Allura optical compensation `1.20`, and a V3 highlight multiplier of `1.12`.
- **Font sizing:** `6.0%` of frame height in landscape and `4.3%` in portrait, capped by an explicit configured size.
- **Typography:** white text, negative primary tracking (`-0.025em`), zero highlight tracking, `0.90` word-spacing factor, and compact `0.16` line gap.
- **Emphasis:** at most one V3 hero word per caption; the first word receives the opening highlight. Semantic analysis selects candidates before typography assigns the highlight role.
- **Effects:** no outline; black shadow with `0.04` font-size offset, `0.06` blur ratio, and alpha `155`; white glow uses alpha `55` for primary text and `75` for highlights with `0.08` blur ratio.
- **Animation:** progressive speech-anchored reveal; `30 ms` perceptual offset, `130 ms` configured reveal delay, `120 ms` primary reveal, `160 ms` highlighted reveal, `200 ms` caption entrance, and bounded initial scales of `0.98`, `0.97`, and `0.96`. Opening picture fade is `600 ms`.
- **Chunking:** current chunker with phrase polish and line-limit fitting; optional phrase-aware dynamic-programming chunker. V3 uses at most two lines and limits landscape caption width to `42%` of the frame.
- **Placement:** when smart adaptive placement is enabled, bottom-center remains the stable baseline, while interior and edge candidates are evaluated using person, protected-head, foreground, clutter, motion, clearance, safe-zone, scene-cut, and movement signals. Placement stays stable within a segment and behind-subject compositing is disabled for V3. Manual category mode explicitly selects static placement instead.
- **Rendering:** existing layout states and renderer are used; V3 output is composed at a constant frame rate of at least 30 fps.

These values are a regression baseline, not universal defaults for every future family.

## 11. Recommended implementation order

1. Define and test data contracts for `VideoProfile`, selection result, `StyleProfile`, `PlacementPolicy`, and `AnimationPolicy`; make `BOTTOM_CENTER_SAFE` the universal static placement default.
2. Add an explicit, deterministic category/style-family input for development and evaluation before building automatic classification.
3. Adapt style resolution to consume one style profile while retaining V1/V2/V3 compatibility wrappers.
4. Allow chunking to consume resolved density and placement to consume a resolved policy without either subsystem knowing the category name. Gate spatial analysis on `PlacementPolicy.type == ADAPTIVE`.
5. Extract a bounded animation policy from existing layout timing only after state/hash regression coverage is expanded.
6. Add rule-based or metadata-based profile selection and measure selection quality on a labeled video set.
7. Add learned/VLM profiling only if the labeled evaluation shows that deterministic evidence is insufficient.
8. Add emotion modulation last, after animation-policy behavior and safety bounds are stable.

Each step should ship behind explicit configuration and preserve the current Style V3 benchmark until a deliberate visual change is approved.

## 12. Things intentionally postponed

- Rich profiler/selection data models beyond the implemented category/profile contracts.
- External semantic, audio, emotion, energy, or VLM classifiers.
- Model/provider selection and new ML dependencies.
- Segment-level category or emotion changes.
- Final palettes and style-family presets beyond the implemented `CLEAN_EDITORIAL` and initial `POLISHED_PROMO` treatment.
- New render paths or one renderer per category.
- Animation extraction from `layout.py`.
- Adaptive placement-policy implementations, placement-engine changes, HUD/object-specific detectors, or semantic scene understanding.
- Shared video-frame caches and profiler performance optimization.
- Automatic classification providers beyond the implemented opt-in transcript baseline and no-op visual adapter.
- Visual changes to V1, V2, V3 or benchmark artifacts.
