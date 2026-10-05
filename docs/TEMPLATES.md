# Current caption templates

NORMAL is a product mode. CREATIVE supports six manual templates. Auto Designer
is not implemented. Classification supplies context, not manual design selection.
The public renderer-generation selector has been removed.

| ID | Grammar | Status |
|---|---|---|
| `normal-subtitle` | Restrained body typography and conventional safe placement | Normal mode |
| `inline_accent` | Inline typography with bounded active-word accent | Current |
| `serif_rail` | Measured separated support/headline groups and subject-aware rail | Visual WIP |
| `stacked_condensed` | Condensed stacked block, whole-caption reveal, difference blending | Current |
| `handwritten_hero` | Handwritten support and bounded hero treatment | Current |
| `redline_kinetic` | Measured kinetic support/hero treatment and red accent | Revision 7 visually accepted / frozen |
| `monochrome_microtype` | Quiet small typography and measured polarity protection | Visual WIP |

`style/template_registry.py` owns identity, revisions, placement vocabulary,
composition and motion. `style/caption_style_presets.py` supplies font/style
primitives. `style/template_adaptation.py` applies bounded emphasis and grammar;
specialized treatment modules own measured group planning. The compiler records
the selected identity/revision in CreativePlan.

Explicit templates suppress category-driven design replacement, contextual
replacement and subject palette overrides. Layout still enforces containment and
platform margins; local contrast protection still applies. Word animation cannot
move the block's base anchor during its display interval.

All six manual launch designs resolve a minimum horizontal design inset of 8%
of frame width before phrase fitting, measured composition and placement. Stronger
portrait (15%), platform and explicit user margins win. Final geometry approval
contains glyph ink, readability support and decorations within this reduced
canvas. The resolved pixel inset is saved in CreativePlan; historical finalized
plans replay their original margins instead of adopting new defaults.

```powershell
python -m src input.mp4 -o creative.mp4 --subtitle-mode creative --caption-style-preset inline_accent --no-ai-creative --no-ai-vision
python -m src input.mp4 -o normal.mp4 --subtitle-mode normal --no-ai-creative --no-ai-vision
```

The active catalog is exactly the IDs above. Retired aliases such as
`podcast-short-clean` and `tech-premium` no longer select designs. The CLI rejects
unavailable IDs; programmatic unknown-ID selection records a deterministic fallback
to `normal-subtitle`. Approved plans replay resolved decisions independently of
the catalog. Do not remap serialized legacy style values to current designs:
their appearance can differ.

## Redline production typography and focus

Revision 7 is visually accepted and frozen after review of the matched ASUS,
Smriti, Tom Holland, Breaking Habits, Motivation and Dying Father benchmark
windows. Emphasis, hierarchy, placement, readability and motion were reviewed;
approved-state replay and export validation passed. Acceptance does not promise
perfect avoidance of burned-in captions/player graphics or false vision detections.
Future changes require a demonstrated production regression or an explicitly
requested redesign. This acceptance note does not advance the template revision
or restyle historical finalized plans.

`redline_kinetic` revision 7 uses genuine bundled Helvetica Now Display ExtraBold
(800) for every word. Support/key contrast comes from size and white/red color,
not font substitution, synthetic bold or stretching. Base typography increases
30% over revision 3; accent/hero roles use relative scales 1.9/2.6 and hero support
uses .90. Body and accent tracking match. The measured landscape group-width cap
is 38%; stronger design/platform margins and portrait usable canvas still apply.

Long authored support rows may regroup into at most three ordered measured rows
before uniform shrinking. Fitting then recovers support scale around the fixed
keyword where measured space allows, retaining at least 2:1 hero/support or 1.6:1
accent/support contrast. Reflow protects compound-word boundaries and keeps
the emphasized role on its own row when recovering support. Short filler beats
use a compact inline build; longer lead-ins keep two words together rather than
isolating an article. All measurement uses Layer 4; fitting, row grouping,
font/color and placement resolve before CreativePlan finalization. Saved plans
keep their approved execution rather than adopting these catalog defaults.

Red focus evaluates the complete spoken phrase, not just a previously selected
span. It reuses quantities, contrast, specific entities,
emotional/domain terms and acoustic prominence. Equal evidence prefers phrase-end
focus rather than the longest word; weak context narration cannot consume red
focus. Generic labels (brand, laptop, feeling, listen) remain below the strong
treatment threshold; meaningful neighboring words stay eligible. Large white
typography and red information beats are independent. This is
a bounded approximation of the supplied F1 reference's editorial choices, not
knowledge of its private authoring process or an Auto designer. The eligible
score floor is 7; strong treatments still occupy at most 35% of blocks, never
adjacent blocks. Hero budget and recovery rules remain unchanged.

Redline uses existing YuNet eye/nose landmarks for coarse screen-facing direction
(not gaze or active-speaker inference). A 60% local consensus prefers that side;
frontal/uncertain faces use safe available side space. Full measured blocks may
reflow within the side pocket before placement, without changing speech. Support
cannot shrink below 55% of its authored scale or 24px. One block retains one
approved base position; the largest caption no longer reserves every other
caption's width. Padded real faces supersede coarse upper-body head proxies;
person/object/occupancy gates remain independent. A one-pixel clearance guard
prevents rounding from rejecting an otherwise valid aside. If no legible aside
fits, conventional fallback is allowed.
Hard occupancy evidence can still force block-boundary movement; this correction
does not claim perfect placement around baked-in source graphics. Other templates
retain their existing placement and rendering. No renderer primitive is added.

Support reveals use a 40ms opacity entrance. Power words use the existing 90ms
eased scale settle from .96 to 1, with no overshoot, bounce or vertical motion.
Redline forbids black stroke and optical edge glow, including local readability
edge injection. Existing shadow and bounded local backing on bright low-contrast
regions remain available. ExtraBold display text at 24px or larger uses a 3:1
sampled luminance contrast target; smaller support retains 4.5:1. Emergency backing
uses compact padding (.035em) and corner radius (.04em), rather than a wide box.
This is a grayscale evidence proxy, not a guarantee of per-glyph RGB contrast. Approved
replay retains the resolved treatment. The Black font face is not bundled:
ExtraBold is the actual licensed face, without synthetic extra weight.

Subject-pocket fitting cannot shrink a HERO key below 1.35 times the resolved
base display size. Facing-side space is tried first, then the existing opposite
face-side pocket; both remain subject to normal face, containment and occupancy
gates. If neither can preserve that size, the complete canvas-fitted block goes
to the existing safe-placement resolver instead of being shrunk into the pocket.
Exceptionally long words remain bounded by the original measured canvas fit:
the size floor never permits overflow. ACCENT and BASE fitting are unchanged.

Validate structural work with template tests, save/load/replay, containment and
readability checks. `scripts/diagnostics/template_smoke.py` compares exact RGBA frame
and approved-state hashes on fixed portrait/landscape speech, with optional sealed
replay encoding. This does not establish ASR or inferred-placement quality.
