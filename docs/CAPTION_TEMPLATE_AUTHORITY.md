# Manual caption template authority

Manual and Auto are separate experiences. The six launch manual IDs are
inline_accent, clean-editorial, educational-focus, tech-premium,
social-punch and cinematic-minimal. Existing additional preset IDs remain
accepted for CLI compatibility; they are not launch catalog entries.

CaptionTemplateSpec composes existing CaptionStylePreset and
CaptionCompositionPolicy primitives. An explicit selection is authoritative;
unknown manual IDs fall back deterministically to normal-subtitle. NORMAL mode
retains its conventional safety contract.

Auto does not resolve a manual template. It currently retains the existing
non-template creative route. Independent coherent Auto direction and bounded
caption treatments are Stage 3 work, not part of this change.

Category defaults, composition, palette scoring, contextual planning and subject
palette recoloring cannot replace an explicit template's visual identity.
Geometry and approved contrast adaptations remain deterministic safety passes.

Both inputs compile through CreativePlan. See DAY32_PLAN_BOUNDARY.md for draft,
finalization, serialization, replay, source identity and export validation.

`podcast-short-clean` is an explicit input alias for `inline_accent`, not a second
production identity. Content profiles never select manual catalog designs. Saved
finalized plans retain their original ID/revision and resolved execution values.

## inline_accent (revision 2)

The first reference-derived production design uses actual bundled Inter Bold 700
(`inter_bold`, Inter_24pt-Bold.ttf) for both roles, uppercase, equal role scales,
slightly tight tracking (-0.01 em) and an inline composition with at most two
measured lines. The existing preset applies a 0.82 base-size multiplier.

`inline-neutral-mint` owns the muted neutral #AEB4B2 and mint #77EAC4 palette.
These are authored palette tokens, not source-derived inference. Existing
readability support may strengthen contrast before finalization.

Category-neutral phrase prominence uses threshold 11.0. The strongest eligible
phrases share a floor(phrase_count * 0.45) accent budget, never adjacent phrases,
and at least 1.4 seconds between selected phrase starts. One meaningful word
within a qualifying semantic span is selected using existing prominence evidence;
weak fillers and automatic opening-word highlights are suppressed. Color applies
only while that selected word is current, then returns to the neutral base.

Motion is explicitly compiled: fixed unit scales, zero Y offset, no entrance zoom,
and an 80 ms fade/reveal. No category, mood, prosody or sequence logic may substitute
bounce or hero motion. Display slots stay fixed across word reveals. Default
placement is bottom-center-safe using existing placement/containment; explicit
placement requests retain their existing safety contract. Automatic genre-based
placement preferences do not alter this design's default.

Template adaptation precedes production measurement and is also enforced by the
compiler. Finalization seals all resolved state colors, geometry, support and
motion. Replay consumes approved execution without consulting the catalog or
repeating inference. The renderer is unchanged.

The remaining four launch entries retain their previous implementations until
individually migrated to the frozen reference families. They are not claimed to
be finished designs.

## monochrome_microtype (revision 2)

The launch identity replaces cinematic-minimal; that old ID is an explicit alias.
Saved finalized plans retain their original resolved execution and are not migrated
or restyled. The catalog still exposes exactly six launch designs.

The bundled registry face library_inter_static_inter_18pt_regular resolves to
Inter 18pt Regular, weight 400. Both typography roles use this face, unit scale,
ordinary tracking and original transcript casing. Canonical words and timings are
unchanged. The preset uses half the ordinary base size; adaptation bounds it to
24-36 pixels with an aspect-aware upper bound of 3.5% of the shorter frame edge
(minimum 24). Layout requests unit scale, two measured lines at most and a 7%
horizontal frame inset. Existing hard containment remains the final safety gate.
No automatic enlargement or semantic hero substitution is enabled.

Palette tokens microtype-monochrome (#D8D8D8) and microtype-monochrome-dark
(#252525) use equal body/accent values. Semantic emphasis is suppressed. Existing
sampled luminance over the measured caption region selects dark text only when
all available interval samples exceed 170; otherwise it retains light gray and
existing readability support. Polarity is stable within each caption block and
is resolved before finalization. This does not desaturate the source video.

The design supplies existing middle-left, middle-right, middle-center and
bottom-center preferences. The normal production planner scores these against
face/person/object/clutter and occupancy evidence; preference only breaks safe
near-ties. Portrait retains its existing middle/bottom candidate restriction.
The existing portrait planner now honors non-bottom design preferences instead
of forcing a bottom tie-break. Existing bottom-first category policies are
unchanged. Category-specific podcast/layer3 planners cannot replace this design's
placement preference. Missing vision or explicit smart-placement opt-out falls
back to middle-center-safe; explicit user placement remains respected.

Motion is only a 40 ms opacity reveal, unit scale, zero Y offset and direct phrase
replacement. Still evidence does not establish any richer motion behavior.
Finalized plans seal geometry, monochrome colors, support and placements. Replay
consults neither the catalog nor creative/placement/polarity inference. Renderer
and speech/alignment implementations are unchanged.
