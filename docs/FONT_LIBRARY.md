# Bundled font library

The font registry contains 292 file-backed faces: 266 newly supplied files in 37
family folders and 26 retained compatibility faces. Across both sets there are
45 families. Existing font keys, preset assignments and optical corrections are
preserved. New keys start with `library_` and encode their relative file path.
Distinct static and variable files remain separately inspectable; duplicate
family names do not overwrite existing keys.

`fonts/catalog.json` records file identity, SHA-256, family, weight, italic flag,
variable axes/defaults, cmap size and license provenance. It is generated offline.
`fonts/semantic_metadata.json` contains editorial family guidance: classification,
personality tags, PRIMARY/KEYWORD suitability and readability cautions. These are
curated judgments, not inferred speech roles or hard-coded category routing.

`typography.py` loads the manifests into the existing `FONT_REGISTRY`. Runtime
requires only the existing standard library and Pillow. No runtime discovery,
font downloads, arbitrary axis control or alternate renderer is added.
Variable files use their built-in default axes. Every static face is selectable.

Creative Planning V2 receives all available registered keys with their actual
face/weight descriptions and shared semantic guidance per family. Metadata is
sent once per family rather than repeated for each weight. Existing per-video
font-count limits, treatment validation and missing-glyph fallback still apply.

## Regenerate

The optional `font-tools` dependency group supplies FontTools for discovery and
validation; it is not required for subtitle rendering.

```powershell
.venv/Scripts/python.exe -m scripts.register_font_library
.venv/Scripts/python.exe -m scripts.register_font_library --check
.venv/Scripts/python.exe -m scripts.preview_font_library --output outputs/font_library
```

Add semantic metadata for a new family before discovery. Unknown families and
missing license files fail discovery explicitly. Discovery updates `catalog.json`
and the generated catalog section in `fonts/SOURCES.md`.

The preview command validates file loading, licenses, representative cmap
coverage and actual Creative Planning V2/V3 rendering. It creates one PNG per
face, a searchable `index.html`, paginated contact sheets and `validation.json`.
Each preview uses the existing caption planner, layout and subtitle renderer;
the additional character specimen is measured using the shared typography tools.

## Validation results

- 292/292 faces loaded and rendered; no failed subtitle samples.
- Eight faces have partial ASCII coverage: seven Orbitron variants lack `^`;
  Rubik Mono One lacks the backtick. Extended sample coverage is recorded too.
  These fonts remain usable for supported text; existing per-caption glyph
  validation rejects unsupported speech. This is not full Unicode certification.
- Full suite: 1,145 tests and 147 subtests passed; two existing Pillow deprecation
  warnings. Focused pre-change and post-change suites each passed 79 tests.
- Built wheel: all 292 fonts and all 348 required font/catalog/license assets
  present. Recursive package data includes the nested directories.
- Individual previews are generated for every face; contact sheets were sampled
  visually. Optical compensation has not been manually calibrated for new fonts.

Chewy and Permanent Marker carry Apache 2.0 licenses; remaining bundled faces
carry OFL 1.1. License files are retained with the assets.
