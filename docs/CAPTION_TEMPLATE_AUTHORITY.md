# Manual caption template authority

Manual and Auto are separate experiences. The six launch manual IDs are
inline_accent, serif_rail, stacked_condensed, handwritten_hero,
redline_kinetic and monochrome_microtype. Existing additional preset IDs remain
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

All six launch catalog identities now use their frozen design-family names.
Engineering implementation does not imply visual acceptance; individual status
is recorded below and remains subject to user review.

## monochrome_microtype (revision 2)

Status: engineering implementation exists, but visual QA failed. This design is
provisional and is not an accepted visual-quality baseline. Its styling is unchanged.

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

## redline_kinetic (revision 2)

Explicit manual identity replaces social-punch in the six-entry launch catalog.
social-punch remains an input alias; its old preset primitive remains available
for legacy callers. Saved finalized execution is never restyled by this migration.
No content category selects this design or its composition grammar.

Reference A (F1) owns white/red color, heavy display typography and sharp phrase
builds. Reference B (the supplied grayscale Short) supplies condensed hero/support
hierarchy, asymmetric stacks and optional subject interaction. Red is not observed
in Reference B. Bundled Montserrat ExtraBold (800) is the body/support role; Anton
Regular (400, intrinsically heavy condensed) is the key/hero role. Optional script
variation is omitted. Neither role depends on a local installed font.

The existing motorsport-red token supplies #FFFFFF body and #FD060A accent.
Category-neutral prominence threshold 11 selects at most floor(blocks * .35)
strong blocks, never neighbors, with at least 1.4 seconds between their starts.
From those blocks, scores >=15 qualify for at most floor(blocks * .10) HERO events,
separated by at least six seconds. Unselected blocks are BASE; remaining selected
blocks are ACCENT. Generic context-only narration (such as represents/becoming)
cannot consume the hero budget. There is no minimum quota or randomness. Meaningful numeric
tokens are preferred within eligible semantic spans. One key word is selected.

BASE uses white Montserrat at unit scale. ACCENT uses .85 support and 1.75 Anton
key scale, with one red word. HERO uses .58 support and 3.1 Anton key scale;
non-numeric heroes are white, quantified heroes may be red. These are relative
roles before measured fitting, not fixed pixel geometry. The grammar supports
inline progressive builds with measured wrapping, asymmetric two-row stacks,
support/hero stacks, support/hero/support sandwiches and isolated single-word
heroes. Every original speech word is retained once and in order.

Ordered row grouping is shared with the existing authored-composition experiment,
without importing its evaluation executor. LayoutEngine is still the only geometry
authority. Per-row actual glyph bounds keep small support rows compact rather than
reserving a hero-height gap. Placement measurement and emitted states use the same
compiled rows and per-word font/scale/color values. CreativeCaption persists these
roles, row boundaries, alignment, intensity and composition labels using existing
portable content-verified font encoding. Approved states seal final fitting,
containment, readability and motion; replay performs no adaptation.

The existing placement planner prefers middle-left/right/center and bottom-center
within its safety vocabulary. Portrait retains middle/bottom restrictions. Missing
evidence falls back to middle-center-safe; explicit placement keeps existing safety
rules. One visible block retains its base position. Optional behind-subject mode
requires an already-approved occlusion opportunity, a HERO block, and at least two
in-interval foreground samples with person confidence >=.8. Weak evidence falls
back to normal foreground. Masks and decisions are sealed for replay.

Motion uses existing progressive speech-onset accumulation, a 60 ms opacity reveal,
unit reveal factors and direct block replacement. No bounce, rotation, base Y
motion, zoom, AI calls or renderer-side creative decisions are added. The existing
contrast/readability and cut-tail passes run before finalization. The renderer,
compositor, ASR and alignment algorithms are unchanged.


## handwritten_hero (revision 2)

The launch catalog migrates tech-premium to this design identity; tech-premium
remains an explicit selection alias. The original preset remains available as a
low-level compatibility primitive. Saved finalized plans keep their historical
identity, typography and approved execution; catalog migration never restyles them.

Support uses the actual bundled Kalam Regular 400 (library_kalam_kalam_regular,
Kalam-Regular.ttf). The registry's caveat_bold alias is actually Kalam Bold; it is
not used or claimed as Caveat. Display uses Anton Regular 400 (anton_regular,
Anton-Regular.ttf), a heavy condensed face. Kalam is a production-safe approximation:
the reference handwriting is rounder and less slanted. Support retains transcript
casing; only the selected display word is uppercased by the existing composition
policy. Canonical speech words and timestamps are unchanged.

Authored palette handwritten-neutral-lime owns white #FFFFFF support and
fluorescent lime #ADFF00 display. Subject palettes cannot replace it. Existing
outline/shadow/backing safety resolves before immutable plan finalization.

Category-neutral prominence threshold 11 supplies at most floor(block_count * .35)
strong blocks, never adjacent and at least 1.4 seconds apart. HERO additionally
requires score 15, at most floor(block_count * .10), and six seconds between starts.
Generic contextual connective words do not consume the hero budget. Budgets are
ceilings, not quotas. BASE uses natural-case handwritten support at relative .95;
ACCENT uses .78 support and 2.1 display; HERO uses .78 support and 3.25 display.
All roles are measured and fitted; automatic enlargement is disabled.

Ordered grammar supports support above hero, beside hero, hero leading support,
two-line support/hero, support/hero/support and isolated display moments. Word order
and timing determine the reveal order: a later hero arrives after earlier support;
a leading hero arrives first. BASE and side-by-side phrases retain ordinary measured
wrapping; authored rows remain within the existing three-row budget. Existing
placement safety evaluates the complete footprint rather than inventing coordinates
inside this grammar. Unsafe footprints use the existing fit/containment safeguards.

Motion uses progressive speech-synchronized accumulation with a 70 ms opacity
reveal, unit animation scale and no Y movement, entrance zoom or bounce. Every
visible block retains measured base geometry. Existing middle-left/right/center and
bottom-center preferences are scored against visual evidence; portrait retains the
existing middle/bottom restriction. No new placement algorithm or masking behavior
is introduced. Exact higher/behind-subject reference positioning is not guaranteed.

The compiler persists design intensity/composition, resolved row and word roles.
Finalization seals actual casing, reveal, color, placement, fit and readability in
approved execution states. Replay never reselects treatments, consults the current
catalog or reruns inference. Layer 4 remains measurement authority and Layer 5 is
unchanged.


### Handwritten visual verification

Engineering visual verdict: VISUALLY ACCEPTABLE. Reviewed production exports,
selected BASE/ACCENT/HERO frames and progressive motion strips against the frozen
reference. This is an engineering review, not an assumption of user acceptance.

| Source | Blocks | BASE | ACCENT | HERO | HERO % | Lime blocks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Breaking Habits | 81 | 59 | 14 | 8 | 9.9 | 22 |
| ASUS | 30 | 21 | 6 | 3 | 10.0 | 9 |
| Smriti | 44 | 35 | 5 | 4 | 9.1 | 9 |
| Tom Holland | 29 | 20 | 7 | 2 | 6.9 | 9 |

All sources had zero adjacent HERO/strong treatments and zero degraded fallbacks.
Sealed states, sampled rendered pixels and speech words/timings matched saved-plan
replay on all four. Full ASUS replay with inference disabled also matched decoded
sample frames. Each MP4 passed existing export validation. Long hero ink containment
and fixed reveal slots are additionally tested on padded portrait/landscape canvases,
after the same execution-geometry approval used by production.

Remaining fidelity differences: Kalam is more slanted than the reference handwriting;
hero-only single-word emphasis is deliberately more selective than some reference
multiword builds; normal foreground placement does not reproduce behind-subject/top
compositions. Reveals use existing opacity rather than the reference's occasional
blurred arrival. Baked-in source graphics remain an existing obstruction limitation.
Long portrait heroes reduce support size during fitting; smaller playback remains
an optical limitation. Generated comparisons, motion strips and detailed diagnostics
are kept outside Git in the designated local artifact directory.


## stacked_condensed (revision 2, initial iteration)

The launch identity replaces educational-focus; the legacy name is an explicit
selection alias, not another production identity. Saved finalized plans retain their
original identity and execution. Manual selection is independent of content genre.

Both roles use the actual bundled Anton Regular 400 (anton_regular, Anton-Regular.ttf),
a heavy condensed display face. Canonical speech text is unchanged; display tokens
are uppercase. Semantic primary spans, numeric roles, keyword color and HERO scale
logic are disabled. Every word in a block uses the same font, color and fitted scale.
The stack is the design event.

Generic Layer 4 measured row grouping considers glyph-slot widths and legal word
boundaries. Dynamic programming minimizes row-width variance with a preference for
up to four rows; a short single word may use one. Attached punctuation cannot start
a new row. All words remain ordered and intact. Longer phrases group into a bounded
stack rather than creating more rows. Actual widest-row width and full measured
stack height fit one relative scale (authored maximum 3.4), within the production
horizontal area and a frame-height budget of 54 percent landscape / 46 percent
portrait. Existing placement and execution-geometry approval enforce final safety. No automatic enlargement is used.

Resolved rows now honor the existing composition line-gap multiplier. This design
uses 0.8: the positive gap is calculated from the existing base-size gap token, while
each row's visible glyph bounds determine its baseline. Default gap behavior remains
unchanged for other production designs. A bounded word-spacing multiplier of 2.4
preserves separation in multi-word rows whose display scale is larger than the ordinary base font. The same spaces enter
row balancing, footprint measurement and emitted slots. Strong visible weight comes
from the actual face, not a semantic weight boost.

Palette uses existing neutral-white: actual authored word fills remain white with
no saturated accent. Existing deterministic outline, shadow and backing support may
adapt for readability before finalization. The reference's cool/blue-looking patches
within glyphs are not interpreted as a new keyword or row-color mechanism; uniform
neutral foreground text is the supported initial identity.

Reference motion samples favor complete phrase appearance, hold and replacement.
The generic whole-caption reveal policy uses the already-measured full stack at the
first speech onset, with a shared 60 ms opacity entrance, unit animation scale and
zero movement. It does not retime canonical words. The existing word accumulation
primitive remains available but is not selected for this design. All display slots
are known before reveal. Middle-center, then side-middle and bottom-center preferences
use existing visual safety evidence. Portrait retains the production middle/bottom
restriction. Ordinary foreground rendering is the fallback; no masking is forced.

Rows, uniform roles, casing, motion and placement resolve before immutable CreativePlan
finalization. Approved execution persists actual safety/readability changes. Replay
neither calls measured grouping nor consults the current catalog. Layer 5 is unchanged.


### Verification and visual review

Engineering visual verdict: **VISUALLY ACCEPTABLE**. User acceptance remains separate.
Final reference comparison, contact sheets and motion strips were inspected after
portrait fitting, header balancing and word-spacing iterations.

| Source | Blocks | 1 row | 2 rows | 3 rows | 4 rows |
| --- | ---: | ---: | ---: | ---: | ---: |
| ASUS | 29 | 0 | 4 | 12 | 13 |
| Breaking Habits | 83 | 8 | 19 | 30 | 26 |
| Smriti | 46 | 3 | 8 | 14 | 21 |
| Tom Holland | 29 | 0 | 5 | 9 | 15 |

All four exported videos passed validation. Approved states and sampled rendered
pixels match saved-plan replay; canonical speech is unchanged. Full ASUS replay
with inference guarded also matched sampled decoded MP4 frames. The final relevant
regression suite passed 769 tests and 63 subtests. All sources had zero row
collisions, clipped glyphs, unstable block positions, forced minimum-font fallbacks,
four-row cap fallbacks, degraded placement fallbacks and masking usage.

Remaining reference differences are partial blue/translucent glyph regions, dark-gray
whiteboard polarity and unrestricted central subject overlap. Existing safe placement
and uniform white text preserve the supported identity. Large stacks can intersect
noncritical subject/product regions; baked-in source graphics remain an existing
obstruction limitation. Selected-placement subject/head bounding-box overlaps are
heuristic evidence, not measured visible face occlusion. ASUS high-overlap product/hand
frames exposed noisy head-region evidence and were reviewed explicitly. Generated
media, detailed diagnostics and verification records remain outside Git.


## stacked_condensed Difference correction (revision 3)

The initial interpretation of blue/translucent glyph patches above is superseded.
Reference frames at 12, 25, 35 and 42 seconds show spatial pixel inversion within
letters: white over black, dark gray over paper and cyan over warm subject regions.
White Difference and white Exclusion are mathematically identical (255 - background),
so these references cannot identify the editor's original mode uniquely. The bounded
production contract uses Difference; no separate Exclusion mode is needed.

CaptionTemplateSpec resolves text_blend_mode="difference" into StyleConfig before
measurement/finalization. White source glyphs, rows, scale, timing and placement retain
the measured stack grammar. The catalog revision advances to 3. Other templates resolve
normal blending. Finalized CreativePlan stores execution StyleConfig and per-state
styles in its existing immutable payload; no additional plan object or schema is added.
Missing fields in historical execution styles default to normal. Historical finalized
plans are never consulted against the updated catalog or restyled on replay.

The existing renderer rasterizes separate support and glyph layers using its same
measured dynamic draw path. The compositor executes RGB abs(background - foreground),
interpolated by only the glyph alpha. Support is ordinary alpha composition outside
that mask. Transparent pixels and gaps are not inverted. Sparse glyph color and alpha
are synchronized to the execution frame clock before splitting; upward onset rounding
prevents revealing a future block early. The existing behind-subject merge can still
restore foreground pixels after the resolved text blend. No masking is forced.

This primitive initially supports measured dynamic states; unsupported legacy draw
modes fail explicitly rather than silently changing the approved blend operation.
The normal render/filter path is unchanged. No sampled text colors or background
heuristics implement the blend, and Layer 5 never selects a creative treatment.

Difference starts without authored shadow, glow, backing or outline. The normal-light
bright-background contrast ladder is inapplicable and is skipped explicitly. Existing
local evidence evaluates inverted foreground contrast instead. Dark/white extremes
need no edge; low-contrast midtones may resolve existing bounded edge support before
finalization. Support stays outside the blended fill and does not replace its color.
The gray-map contrast estimate remains a luminance proxy; exact mid-gray inversion
intrinsically has low contrast. Replay consumes the resolved support without inference.

Pixel tests exercise opaque and fractional-alpha inversion, unchanged transparent
pixels, antialiased glyph layers, support separation, historical defaults and normal
path pixels. A sparse phrase-replacement fixture reproduces broken letters without
clock synchronization and passes with it. Four production sources are rerendered and
reviewed against the actual family reference, including light panels, wood, warm skin,
dark space and multiple underlying colors inside the same word. Review media remains
outside Git.


Correction verification: 781 tests and 63 subtests passed in the complete relevant
production suite; the additional real Difference export/replay case passed afterward.
Legacy style/occlusion/pipeline checks passed 73 tests. Across 20 historical plans,
178 sampled raster states match the pre-change renderer byte-for-byte and retain
normal blending, including revision-2 stacked plans. All four new stacks preserve
canonical speech, resolved rows, timing, scale, opacity and base coordinates exactly
relative to the initial implementation. Each final MP4 passes export validation.
The Difference-only auxiliary stream is bounded by the saved source duration.

Visual correction verdict: **VISUALLY ACCEPTABLE** for engineering review. Actual
reference/production close-ups show continuous image-dependent color within letters,
including skin, wood and light panels. Restrained local edge support can remain visible
on low-contrast midtones; gray-map evidence is conservative. Safe side placement still
differs from the reference's unrestricted subject overlap. No new obstruction detector,
segmentation system or template-specific pixel operation was added.


## serif_rail (revision 2)

`clean-editorial` is now an explicit alias to the sole canonical `serif_rail`
identity. Its legacy preset remains an implementation/CLI compatibility primitive;
finalized historical plans retain their saved execution rather than being restyled.

Reference evidence: `breaking_habits_neural_trick_clip (5).mp4` shows intermittent
uppercase serif headlines with a static thin horizontal rail below, a much smaller
sans support zone lower in frame, progressive support, and support-only recovery
blocks. No animated line drawing, bounce, scale pulsing or additional color is used.

Registered `cormorant_garamond_semibold` resolves to bundled Cormorant Garamond
SemiBold 600 for the headline. `inter_medium` resolves to Inter_24pt-Medium.ttf,
Inter 500 for support. Both display roles use uppercase without changing canonical
words. Cormorant is the closest verified bundled approximation, not an assertion of
the original font's identity. Default support is 0.52 of the resolved base size,
with a 24 px planning floor; headline starts at 1.7. Long titles wrap into at most two measured rows, then
fit independently before complete-group measurement so support is not shrunk by
a long name. Titles that cannot retain a 2.2:1 role-scale contrast fall back to
support-only. Base
size is capped at 64 px and automatic enlargement is disabled.

Existing phrase prominence runs with category=None and threshold 11. A maximum
floor(block_count * .45) of blocks may have transcript-derived 1–3 word headline
spans, leaving at least one source word in support. Generic connective/adjectival
headings do not spend this budget. Strongest scores win deterministically; selected
blocks cannot be adjacent and must start at least two seconds apart. There is no
HERO ladder, keyword color, category routing or AI. Every source word remains
covered once with its original timing; the headline span occupies the upper zone
and surrounding speech occupies support. Support-only blocks have no divider.

Composition vocabulary is centered headline/rail/support or centered support-only.
The headline appears at block onset; support accumulates in fixed speech-aligned
slots with a 60 ms fade. All scales are fixed and Y offsets are zero. The static
rail is measured before finalization; its width is .94 of the measured safe available
width, with a .9 frame-width landscape cap and platform margins. Thickness is
.025 base em (at least one pixel). Rail sits just below headline ink; the reserved
headline/support gap is .20 frame height, bounded at 12 base em. Headline uses one or, only when fitting requires it, two rows. Support uses one
line where measured width permits, otherwise two balanced measured rows. A complete
composition has at most four rows across its two distinct zones. The
complete group participates in the existing placement and containment authority.

Canonical neutral-white supplies white text and a white rail with normal blending.
Subject palettes cannot replace this identity. Existing shadow/edge/readability
adaptations are resolved before final approval. Palette and decoration geometry,
casing, row grouping, reveal, safety and template revision are all persisted in
CreativePlan; replay never selects them again. Renderer only executes approved
word/decoration states. Historical states default to no decoration.

Visual review found middle-position foreground titles crossing faces on Smriti
and Tom Holland. The existing planner averages occupancy over the complete group;
a wide rail and reserved negative space dilute that score. The safe fallback therefore
narrows the existing production candidate vocabulary to bottom-center, with the
same scoring, occupancy exclusions, degraded fallback, containment and block
stability. Other templates retain their unrestricted existing vocabulary. The
resolved placement is saved before finalization; no renderer-side avoidance is
introduced. Ordinary foreground is used and no masking is forced. The reference's
upper/head-level typography and foreground occlusion are a known fidelity gap.
No new placement algorithm or segmentation architecture was added.

Engineering visual review: VISUALLY ACCEPTABLE for the bounded foreground design,
with remaining reference-fidelity and source-graphic limitations. Four full exports
(Breaking Habits, ASUS, Smriti, Tom Holland) were reviewed using contact sheets,
motion strips, reference comparison and degraded-placement frames. Headline rates
were 30.9%, 27.6%, 20.0% and 34.5%; no adjacent headline events. All approved
geometry passed collision, clipping, stable-position and minimum-support-size checks.
Existing occupancy marked 4, 4, 6 and 0 blocks degraded respectively: source
subscription/player graphics can still obscure support. This is not a claim of
perfect visual obstruction safety. The reference font is approximated by the
bundled Cormorant face; support uses word fades rather than partial-character
reveal. The thin white rail can lose contrast on bright footage.

Verification: 869 tests and 65 subtests passed. All four saved executions replayed
equivalent states and sampled overlay pixels; five decoded ASUS full-replay frames
matched exactly, with inference guards and export validation passing. Historical
regression covered 20 plans / 178 sampled states across the other five templates,
with unchanged rendered pixels. No Auto implementation was added.


### Subject-relative headline regions

Only new serif_rail production runs resolve this optional behavior. Typography,
headline selection/budgets, palette, reveal and support styling are unchanged.
Support keeps its existing measured lower safe slots. After existing style and
readability resolution, the deterministic manual adapter evaluates three authored
headline candidates: shoulder, subject-left, subject-right. Short titles can sit
beside the protected head; the measured full-width rail retains horizontal
alignment and moves vertically with the headline. Every visible block holds one
resolved geometry. No subject chasing, new detector, or free-form coordinates.

Existing person masks must be available at confidence >= .75 throughout the
sampled display interval, with endpoint evidence within one second and no cut.
Candidates must remain within Layer 4 safe bounds, clear protected facial pixels
and critical-object glyph intersections, and keep at least 70% total glyph alpha
and 60% of every word visible. The moving-mask union envelope is checked too.
Visible-pixel contrast uses the existing readability math/policy. If these gates
or unmodified support/geometry approval fail, retain the current safe composition.
The foreground mask is the existing person map, not unrelated product occupancy.

The existing compositor accepts optional approved foreground_regions tuples
(start, end, left, top, right, bottom). After temporal mask smoothing, restoration
is clipped to those timed headline/rail regions. The source picture is restored
above the background text through the person mask; support remains foreground.
Approved region activation spans the actual visible hold without modifying speech
or OcclusionDecision timing. Masks, clip regions, decisions and exact measured
states are sealed in the existing execution payload; no CreativePlan schema or
semantic change and no second renderer. Historical plans omit the optional clips
and execute their original saved settings. Replay does not invoke this adapter.

Validated with model-free unit/integration tests and portrait/landscape excerpts
from ASUS, Breaking Habits and Smriti. The Smriti sample demonstrates a subject-left
headline and masked rail; the other two samples deliberately retain fallback.
This is a confidence-gated editorial capability, not guaranteed occlusion on every
video. Existing baked-in graphic obstruction and segmentation-edge limitations
remain. Generated review material stays outside Git.

### Serif editorial pocket execution

The Serif adapter scores a bounded left pocket, right pocket and upper-shoulder
placement; a contained safe top composition is considered before retaining the
original conventional fallback. Candidates use measured glyph rectangles, free
area across the block, subject distance, contrast and containment. A pocket that
does not fit is rejected rather than clamped through the person. The existing
one/two-row headline grammar can rebalance a phrase without changing its fonts,
weight, scale, word order, reveal or timing. Support never moves.

Face/head maps and existing normalized face boxes form a padded exclusion area.
No headline rectangle may intersect it. Subject overlap is limited to 15 percent
of total glyph alpha and 25 percent of each word width; scoring strongly favors
clear negative space. Rail alignment follows the chosen keyword.

Overlap requires stable existing person masks (minimum consecutive IoU .85 and
confidence .9). Weaker evidence may still approve a wholly nonoverlapping pocket,
with a short foreground divider. Failed evidence/candidates retain the original
safe composition. Only approved pockets may opt into block occlusion; reliable
masks alone cannot enable masking a rejected headline placement.

New executions seal headline_blocks and their exact state membership/mask settings
in the existing CreativePlan execution payload. The existing renderer finishes
all headline glyphs, edges and decorations on one RGBA layer. Final alpha clipping
precedes support compositing; no later text pass occurs. Bounded mask retention
preserves approved block mode and unexpected failures fail export. No schema,
font, palette, motion, speech or other-template change. Historical saved plans
keep their saved positions and original compositor operations.
