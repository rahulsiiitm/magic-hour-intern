# Creative Style Intelligence V1

> [!NOTE]
> **HISTORICAL FOUNDATION**  
> This document details early heuristic category-based styling rules and font pairings.  
> **Canonical Target Architecture:** See [docs/CREATIVE_ENGINE_ARCHITECTURE.md](CREATIVE_ENGINE_ARCHITECTURE.md).  
> **Current Subsystem Contract:** See [docs/SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md).


V3 production now resolves creative intent after the existing category, caption
chunking, and semantic hero analysis. `CreativeProfiler` derives bounded intent
from those words and category plus three reduced frames. `StyleSelector`
(`select_creative_style`) deterministically chooses an approved library record.
`resolve_creative_style` resolves bundled fonts and bounded existing V3 effects
and motion. The same production layout, planners, compositor, and renderer run.

There is no generative model, model-selected font/color/animation parameter,
new dependency, or font download. Existing semantic hero indices, transcript
classification, alignment, chunking, and category routing are unchanged.

## Controls and compatibility

- `PipelineConfig.creative_style=True` is the V3 default.
- `creative_style=False`, or CLI `--no-creative-style`, retains legacy category
  style resolution. Explicit `caption_style_preset` overrides creative selection.
- Legacy FontRole values remain `normal` and `editorial`. New semantic roles
  BASE, EDITORIAL, EMOTIONAL, TECHNICAL, NUMERIC, IMPACT map into those values.
- Production excludes all top/upper candidates and normalizes manual top
  requests to bottom-center-safe in both modes. Internal legacy planners keep
  their compatibility behavior unless `production=True` is supplied.
- A shared maximum geometry envelope of legacy and selected creative styles
  is used in both flag modes. This prevents font/effect changes from steering
  anchor decisions while keeping original caption membership and timestamps.
  Thus rollback restores styling, not the formerly allowed top placements.
- Each display segment has one placement. General production placement cannot
  split it at cuts; Podcast V1.1 remains responsible for podcast planning.
  Existing silent-tail cut trimming and measured bottom-margin correction stay
  active. No V1.1 thresholds were tuned here.

## Profile and selection

`CreativeProfile` is frozen and validates all enum fields and finite [0,1]
confidence. Fields: category, mood, energy, tone, visual_density,
visual_character, typography_intent, motion_intent, effect_intent,
emphasis_density, confidence. Energy reuses MotionIntensity; tone reuses Tone.

Personal pronouns plus at least two distinct emotional terms support a
reflective/vulnerable profile. Product content with at least two technical terms
supports technical intent. Existing serious/excited lexical rules and category
defaults cover other cases. These confidence values are heuristic evidence
grades, not calibrated probabilities or acoustic emotion measurements.

Category confidence below 0.60 or unavailable category retains the resolved V3
safe default. Profile confidence below 0.60 selects the category default.
Otherwise rank within the category: mood match +4, typography +2, effect +1,
motion +1, high-density/minimal-motion suitability +1, category default +0.1.
Stable sorted IDs break ties. Tone/energy affect intent upstream, never placement.
Invalid profile objects or forged style records cannot resolve renderer values.

## Approved fonts

Every existing category has three library records, 27 total. Pairings below use
only the font registry's bundled assets. The first entry is the category default.

| Category | Approved pairing IDs |
|---|---|
| Podcast / Interview | clean_information, podcast_editorial, podcast_emotional |
| Talking Head | clean_information, podcast_editorial, podcast_emotional |
| Educational | clean_information, education_editorial, tech_specification |
| Product / Tech (including product promo) | tech_promo, tech_geometric, tech_specification |
| Social Entertainment | clean_information, social_playful, impact |
| Gaming | tech_specification, impact, tech_geometric |
| Sports | impact, tech_geometric, clean_information |
| Cinematic | cinematic_serif, cinematic_editorial, podcast_editorial |
| Other | clean_information, education_editorial, tech_promo |

| Pairing | Base | Accent |
|---|---|---|
| clean_information | Inter Medium | Inter Bold |
| podcast_editorial | Montserrat Bold | Instrument Serif Italic |
| podcast_emotional | Montserrat Bold | Allura Regular |
| tech_promo | Manrope Medium | Manrope ExtraBold |
| tech_geometric | Space Grotesk Medium | Poppins ExtraBold |
| tech_specification | Inter Medium | Rajdhani Bold |
| education_editorial | Manrope Medium | Instrument Serif Italic |
| social_playful | Poppins SemiBold | Caveat Bold |
| impact | Barlow Condensed SemiBold | Anton |
| cinematic_serif | Cormorant Garamond SemiBold | Cormorant Garamond Bold |
| cinematic_editorial | Inter Medium | Playfair Display Bold |

Allura is restricted to an already selected EMOTIONAL hero, at most one word per
caption; the rest stays readable sans. Technical profiles accept only TECHNICAL,
NUMERIC (a selected numeric hero with technical context), and IMPACT roles.
Other selected semantic heroes keep the base font in those profiles. This does
not promote a new hero or emphasize every number. V1 maps roles to two physical
faces per video, preserving the existing renderer's FontRole compatibility.

## Approved effects, motion, composition

All glow is selective: base alpha is zero. Hero alpha is bounded to 85/255;
shadow alpha to 110/255; blur ratio to 0.02–0.08; shadow blur to 0–2px.

| Effect | Hero alpha | Blur ratio | Shadow alpha / blur |
|---|---:|---:|---:|
| none | 0 | .04 | 0 / 0 |
| soft-white | 55 | .055 | 25 / .8 |
| warm-white | 48 | .06 | 30 / 1 |
| crisp-white | 65 | .03 | 85 / 1 |
| soft-neutral-shadow | 0 | .04 | 100 / 1.2 |
| subtle-bloom | 75 | .07 | 50 / 1 |

Warm profiles use approved RGB (255,247,235); other glows remain white. No
arbitrary downstream color selection is permitted. Emotional styles request
TWO_LINE_BALANCED; other V1 records use INLINE. Existing measured composition
fallbacks prevent unsafe special layouts. Caption casing is inherited, and the
resolved hero scale is capped at 1.55 after font optical compensation.

Existing V3 entrance duration is 240ms for calm editorial, 140ms for controlled
energetic, 180ms for minimal. Hero reveal scale starts at .97/.92/1 respectively.
Word onset, reveal duration, and alignment remain unchanged. These are local
word effects and cannot change base anchor/X/Y.

Prosody is **inactive**, including these runs. `prosody.py` has the bounded
production data/factor implementation, but real audio extraction and evaluation
time-warp adapters remain in scripts. They were not imported into production.
Enabling the existing `prosody_enabled` field does not activate that adapter.

## Production-path verification

The comparison command calls `run_pipeline` with real ASR/alignment and normal
vision, layout, animation, and compositor. Only `creative_style` differs.
No recording mocks or substitute captions are used. JSON diagnostics include
the actual completed states, semantic roles, approved fonts/effect/motion,
planner, placements, visual bboxes, and frame margins. HTML plays both final
encoded videos. `--creative-only` skips the rollback comparison.

```powershell
.venv/Scripts/python.exe -m pytest tests -q -p no:cacheprovider --basetemp=.tmp/creative_tests
.venv/Scripts/python.exe -m scripts.render_creative_comparison assets/inputs/tom_holland_social_anxiety_01.mp4 --category podcast-interview --output-dir outputs/creative_v1/full/tom
.venv/Scripts/python.exe -m scripts.render_creative_comparison assets/inputs/asus_product_tech.mp4 --category product-tech --output-dir outputs/creative_v1/full/asus
```

The comparison runner uses the locally available `small.en` CPU/int8 model.
Normal application CLI settings remain unchanged. Offline environment variables
may be set when the existing ASR/alignment model caches are present.

Limitations: lexical affect is coarse (sarcasm/negation and nuanced multilingual
tone are not modeled); three frames are a sparse visual sample; confidence is
not calibrated; technically styled words remain constrained by existing ASR
and hero selection. More category-specific visual reviews are needed beyond
the podcast/product acceptance runs before claiming equal polish everywhere.
