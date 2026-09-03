# V3 Roboto Bold + Allura: Tom-only preview

Only Tom Holland has been regenerated. Bucket remains byte-identical to its
previous Montserrat V3 output, metadata and comparison, pending visual review.
Previous Tom artifacts were saved under `reports/media/v3_montserrat_before_roboto/`.

## Typography

- Pair key: `veed_script`.
- Primary: `roboto_bold`, Roboto Bold 700, resolved optical scale 1.00.
- Highlight: `allura_regular`, resolved optical scale 1.50. The pair uses 1.25
  with Allura's existing font compensation of 1.20, so the total is exactly 1.50.
- Primary tracking: -0.025em; script tracking: 0.
- Base size: unchanged 0.060H landscape / 0.043H portrait. Tom resolves to
  64px Roboto and 96px Allura.
- Outline: 0; existing shadow alpha 155, offset 3px and blur 3.84px on Tom.
- Existing script optical baseline compensation remains -0.025 of its own em.

The font-pair architecture, progressive reveal, semantic candidate selection,
smart placement algorithm and segmentation settings were not changed. Geometry
and placement are recalculated from the new font's actual metrics. Four caption
placement selections differ from the preceding Montserrat render; the planner
and its thresholds are unchanged. Word timestamps, all 32 caption chunks and
hero selections match the preceding V3 build. There are 262 subtitle states.

## Font provenance

Roboto was obtained from the canonical [Google Fonts Roboto directory](https://github.com/google/fonts/tree/main/ofl/roboto),
version 3.015 (upstream commit `91d5d3e5b81efa04a77925cc609fdcdd7ee663d1`).
The upstream release-asset host could not be reached, so the canonical variable
TTF was instantiated at native `wght=700`, `wdth=100` with the already available
fontTools 4.64.0. This creates a genuine static Bold face; no synthetic bold or
horizontal stretching is used. OS/2 weight 700, width class 5, family/style
Roboto/Bold and absence of variable axes were verified.

Bundled files: `magic_hour_subtitles/fonts/Roboto-Bold.ttf` and
`magic_hour_subtitles/fonts/OFL-Roboto.txt` (SIL Open Font License 1.1).
Source and static binary hashes are documented in the fonts' `SOURCES.md`.
Montserrat remains available for previous styles but is absent from V3's pair.
No runtime dependency or user-facing control was introduced.

## Validation

All 195 tests pass, including V1/V2 frozen pixel/state snapshots and static font
weight verification. The Tom output and comparison fully decode. The geometry
audit verifies cumulative visibility, positive timings, fixed prior-word
coordinates, two-line limits and every rendered alpha box fitting its measured
placement rectangle. All baseline, V1, V2 and Veed hashes remain unchanged, as do
the Bucket V3 output, metadata and comparison.

Tom pipeline runtime: 84.91s. Maximum full-block person occupancy: 0.0936; protected-head conflicts: 0.

Only the existing CPU/int8 fallback ran because the host lacks the CUDA library; transcription code and model configuration were not modified.

## Review artifacts

- [tom_holland_social_anxiety_01.mp4](D:/magic-hour-intern/benchmarks/style_v3_outputs/tom_holland_social_anxiety_01.mp4)
- [tom_holland_social_anxiety_01_style_v3.json](D:/magic-hour-intern/benchmarks/metadata/tom_holland_social_anxiety_01_style_v3.json)
- [tom_holland_social_anxiety_01_style_v3_comparison.mp4](D:/magic-hour-intern/benchmarks/reports/media/tom_holland_social_anxiety_01_style_v3_comparison.mp4)
