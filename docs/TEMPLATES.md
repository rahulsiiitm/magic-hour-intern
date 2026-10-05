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
| `redline_kinetic` | Measured kinetic support/hero treatment and red accent | Current |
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

`redline_kinetic` revision 4 uses genuine bundled Helvetica Now Display ExtraBold
(800) for every word. Support/key contrast comes from size and white/red color,
not font substitution, synthetic bold or stretching. Base typography increases
30% over revision 3; accent/hero roles use relative scales 1.9/2.6 and hero support
uses .90. Body and accent tracking match. The measured landscape group-width cap
is 38%; stronger design/platform margins and portrait usable canvas still apply.

Long authored support rows may regroup into at most three ordered measured rows
before uniform shrinking. All measurement uses Layer 4; fitting, row grouping,
font/color and placement resolve before CreativePlan finalization. Saved plans
keep their approved execution rather than adopting these catalog defaults.

Red focus reuses semantic spans, quantities, contrast, specific entities,
emotional/domain terms and acoustic prominence. Equal evidence prefers phrase-end
focus rather than the longest word; weak context narration cannot consume red
focus. Large white typography and red information beats are independent. This is
a bounded approximation of the supplied F1 reference's editorial choices, not
knowledge of its private authoring process or an Auto designer. Accent/hero
budgets and recovery rules remain unchanged.

Redline's existing subject-reading mode also checks detected padded face boxes
for conventional candidates: coarse person-map averages must not hide enlarged
text crossing a face. If no aside pocket fits, conventional fallback is allowed.
Hard occupancy evidence can still force block-boundary movement; this correction
does not claim perfect placement around baked-in source graphics. Other templates
retain their existing placement and rendering. No renderer primitive is added.

Validate structural work with template tests, save/load/replay, containment and
readability checks. `scripts/diagnostics/template_smoke.py` compares exact RGBA frame
and approved-state hashes on fixed portrait/landscape speech, with optional sealed
replay encoding. This does not establish ASR or inferred-placement quality.
