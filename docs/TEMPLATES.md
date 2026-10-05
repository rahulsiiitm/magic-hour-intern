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

Validate structural work with template tests, save/load/replay, containment and
readability checks. `scripts/diagnostics/template_smoke.py` compares exact RGBA frame
and approved-state hashes on fixed portrait/landscape speech, with optional sealed
replay encoding. This does not establish ASR or inferred-placement quality.
