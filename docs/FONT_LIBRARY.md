# Bundled font library

The font registry contains 296 file-backed faces (278 catalogued files) and 15
compatibility aliases. `catalog.json` lists 47 families, one folder each.
Additions after the initial library: IM Fell English Regular (OFL, Igino Marini, from
Google Fonts `google/fonts/ofl/imfellenglish`) for the Sara template; Lobster
Regular (OFL, Pablo Impallari, from `google/fonts/ofl/lobster`), added for the retired Milo draft; Barlow
Condensed Bold (OFL, The Barlow Project Authors, Google Fonts static v1.408 from
`google/fonts/ofl/barlowcondensed`) for Pastor headlines; Gaegu Regular (OFL,
The Gaegu Project Authors / JIKJI SOFT, from `google/fonts/ofl/gaegu`, 3.1 MB
because it carries Hangul) for the Skyline lead-in; Druk Wide Medium
(Commercial Type, proprietary, LICENSE STATUS: PENDING; this copy is a
web-font release, see `Druk_Wide/README.md`) for Overdrive; Gloock Regular
(OFL, The Gloock Project Authors, from `google/fonts/ofl/gloock`) for Horizon;
Londrina Solid Black (OFL, The Londrina Solid Authors, from
`google/fonts/ofl/londrinasolid`) as Swatch's layout measuring face (its
ransom-note letters are drawn from 17 bundled OFL faces listed in
`caption_style_presets.SWATCH_CUTOUTS`, plus Lobster and Permanent Marker in
its `chaotic` look); Bricolage Grotesque (OFL, The
Bricolage Grotesque Project Authors, from `google/fonts/ofl/bricolagegrotesque`)
with Medium and Bold cuts instanced at optical size 14 for Caret. Existing
font keys, preset assignments and optical corrections are preserved. New keys start with `library_` and encode their relative file path.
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

Contextual creative planning receives all available registered keys with their actual
face/weight descriptions and shared semantic guidance per family. Metadata is
sent once per family rather than repeated for each weight. Existing per-video
font-count limits, treatment validation and missing-glyph fallback still apply.

## Regenerate

The optional `font-tools` dependency group supplies FontTools for discovery and
validation; it is not required for subtitle rendering.

```powershell
.venv/Scripts/python.exe -m scripts.maintenance.register_font_library
.venv/Scripts/python.exe -m scripts.maintenance.register_font_library --check
.venv/Scripts/python.exe -m scripts.showcase.preview_font_library --output outputs/font_library
```

Add semantic metadata for a new family before discovery. Unknown families and
missing license files fail discovery explicitly. Discovery updates `catalog.json`
and the generated catalog section in `fonts/SOURCES.md`. A file whose SHA-256
is unchanged keeps its recorded licence, source, display name and glyph count
(`RECORDED_FIELDS`), so hand-recorded provenance survives regeneration: a
proprietary face shipped beside a `LICENSE.txt` is never relabelled
Apache-2.0. Add new fonts through discovery, not by editing the catalog.

The preview command validates file loading, licenses, representative cmap
coverage and actual Creative Planning V2/V3 rendering. It creates one PNG per
face, a searchable `index.html`, paginated contact sheets and `validation.json`.
Each preview uses the existing caption planner, layout and subtitle renderer;
the additional character specimen is measured using the shared typography tools.

## Catalog validation snapshot

- 292/292 faces loaded and rendered; no failed subtitle samples.
- Eight faces have partial ASCII coverage: seven Orbitron variants lack `^`;
  Rubik Mono One lacks the backtick. Extended sample coverage is recorded too.
  These fonts remain usable for supported text; existing per-caption glyph
  validation rejects unsupported speech. This is not full Unicode certification.
- Test counts and packaging outcomes from the original catalog change are not
  current guarantees. Run the repository's current test suite after changes.
- Individual previews are generated for every face; contact sheets were sampled
  visually. Optical compensation has not been manually calibrated for new fonts.

## Licenses and packaging

Chewy and Permanent Marker carry Apache 2.0 licenses. Two faces are proprietary:
Helvetica Now Display ExtraBold (Monotype; the owner confirmed bundling and
server-side rendering under their Monotype agreement) and Druk Wide Medium
(Commercial Type; Overdrive; license **pending**). The remaining faces carry
OFL 1.1, including Passion One Black (Fontstage, from `google/fonts/ofl/passionone`),
which replaced the unlicensed Gill Sans Ultra Bold Condensed for Pastor
headlines on 2026-11-13. License files are retained with the assets.

A family whose README contains `LICENSE STATUS: PENDING` stays in the source
checkout for development but is left out of the sdist and wheel (`setup.py`,
`MANIFEST.in`). Today that is Druk Wide, so an installed package cannot run
Overdrive: selecting it raises `FileNotFoundError` naming the missing font. When
the license is in place, record it in that README and remove the marker.
