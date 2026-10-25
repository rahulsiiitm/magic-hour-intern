# Current caption templates

NORMAL is a product mode. CREATIVE supports six manual templates, all offered in
Studio and the CLI: Redline and Sara, and four experiments. Auto Designer
is not implemented. Classification supplies context, not manual design selection.
The public renderer-generation selector has been removed.

| ID | Grammar | Status |
|---|---|---|
| `normal-subtitle` | Restrained body typography and conventional safe placement | Stable: conventional Normal mode |
| `redline_kinetic` | Subject-aware placement, kinetic support/hero treatment and red accent | Conditional: revision 8; bounded placement fallbacks; product acceptance pending |
| `sara` | tscaps Sara recreation: IM Fell English, glow stack, balanced rows, per-word fade | Conditional: revision 3 design accepted; not production certified |
| `milo` | tscaps Milo recreation: Lobster small words over a giant Anton difference-blended last word; landscape face-side composition | Conditional: revision 3 (readability); Studio and CLI; not production certified |
| `ezra` | tscaps Ezra recreation: left-aligned Inter lines around one isolated Playfair Display word; landscape face-side composition | Conditional: revision 2 experiment; Studio and CLI; acceptance pending |
| `glow_script` | VEED glow + script word recreation: one centred white Inter Bold line with a black bloom and an occasional Pinyon Script word | Conditional: revision 1 experiment; Studio and CLI; human review against the VEED export pending |
| `lime_card` | VEED lime card recreation: each block's opening word(s) on a huge lime card behind the speaker, the rest on a plain white bottom subtitle line | Experiment, CLI only (`CLI_ONLY_TEMPLATE_IDS`): not in Studio or the HQ integration; founder review against the VEED export pending |
| `pastor` | A huge yellow Anton headline on every block over short lower-case support, top reading line, pop-from-below headline motion | Conditional: revision 3 experiment; Studio and CLI; a block spanning a cut from forbidden burned-in text can still cover the face |

Status vocabulary: **stable** describes the established conventional mode;
**conditional** requires the stated review or content constraints; **unstable**
has known unresolved behavior failures. These labels do not certify every input.

`style/template_registry.py` owns identity, revisions, product labels,
placement vocabulary, composition and motion. `MANUAL_TEMPLATE_IDS` (launch
templates, then `EXPERIMENTAL_TEMPLATE_IDS`) is the one list Studio and the CLI
offer; Studio marks experiments. `CLI_ONLY_TEMPLATE_IDS` are experiments
reachable only through `--caption-style-preset`. Landscape face-side templates are placed by
the grammar planner `template_adaptation.landscape_face_side_planner` returns,
and every face-side placement then passes the shared readable-type floor
(`resolved_caption_fit.below_readable_floor`, 4.5% of frame height) or keeps
its reading line. `style/caption_style_presets.py` supplies font/style
primitives. `style/template_adaptation.py` applies bounded emphasis and grammar;
specialized treatment modules own measured group planning. The compiler records
the selected identity/revision in CreativePlan.

Status is documentation, not runtime behavior.
Redline revision 8 is being revised following explicit user feedback; prior
engineering acceptance does not cover the current design changes.

## Template development strategy

New templates are not invented designs. Each recreates one proven commercial
caption template (for example from Submagic, Captiks, OpusClip or VEED) with high
fidelity: font family/weight/proportions, hierarchy and line arrangement, palette
and keyword highlighting, spacing, position and alignment, entrance/reveal/exit
timing and easing, word grouping and rhythm, and outlines/shadows/backgrounds.
The reference is not reinterpreted or mixed with other styles.

Magic Hour adapts only the engineering needed to run it on real content: ASR
timing and alignment, phrase-aware chunking, text measurement and fitting,
resolution/aspect handling, playable export, platform safe areas, deterministic
CreativePlans/replay, and necessary readability/collision safeguards. Smart
placement stays available but does not override the reference's composition.

Workflow per template: (A) research actual reference footage, screenshots,
exports and documentation, never properties from memory; (B) reverse-engineer it
frame by frame, separating observed behavior from assumptions; (C) implement it
as a separate versioned template on existing infrastructure; (D) render matched
windows and compare against the reference at the same timestamps for design,
animation, timing, readability and playback, correcting differences rather than
redesigning.

Explicit templates suppress category-driven design replacement, contextual
replacement and subject palette overrides. Layout still enforces containment and
platform margins; local contrast protection still applies. Word animation cannot
move the block's base anchor during its display interval.

All manual templates resolve a minimum horizontal design inset of 8%
of frame width before phrase fitting, measured composition and placement. Stronger
portrait (15%), platform and explicit user margins win. Final geometry approval
contains glyph ink, readability support and decorations within this reduced
canvas. The resolved pixel inset is saved in CreativePlan; historical finalized
plans replay their original margins instead of adopting new defaults.

```powershell
python -m magic_hour_subtitles input.mp4 -o creative.mp4 --subtitle-mode creative --caption-style-preset sara --no-ai-creative --no-ai-vision
python -m magic_hour_subtitles input.mp4 -o normal.mp4 --subtitle-mode normal --no-ai-creative --no-ai-vision
```

The active catalog is exactly the IDs above. Retired aliases such as
`podcast-short-clean` and `tech-premium`, and the retired templates
`inline_accent`, `serif_rail`, `stacked_condensed`, `handwritten_hero`,
`monochrome_microtype` and `redline_keyframe_motion`, no longer select designs. The CLI rejects
unavailable IDs; programmatic unknown-ID selection records a deterministic fallback
to `normal-subtitle`. Approved plans replay resolved decisions independently of
the catalog. Do not remap serialized legacy style values to current designs:
their appearance can differ.

## Redline production typography, placement and focus

Revision 8 places captions beside the speaker on the side they face, at lip
level (a speech-bubble feel), held for the shot, in the cinematic style of the reference
(`assets/inputs/f1_cinematic_editorial_reference.mp4`): short 1-4 word groups,
rare red landing words, clean type with a soft shadow and no outline. Historical sealed plans retain their approved appearance.
Reproduce current windows with `scripts/benchmark/evaluate_template_windows.py`.

**Typography.** Genuine bundled Helvetica Now Display ExtraBold (800) for every
word; support/key contrast comes from size and white/red color, not font
substitution, synthetic bold or stretching. Accent/hero relative scales 1.9/2.6,
hero support .90, landscape group-width cap 38%. Long support rows may regroup
into at most three measured rows before uniform shrinking, retaining at least
2:1 hero/support or 1.6:1 accent/support contrast. Every row is centered on the
block's axis (revision 7 alternated left/right rows).

**Placement.** The existing `PlacementPlanner` uses confident YuNet faces
(`face_directions`, >= .7), with 2.5% short-side clearance; upper-person proxies
are ignored. A confident-direction majority over visible frames selects the
side, or horizontal space breaks an unclear direction. A face must appear in
at least half of a block's visible frames; one-off detections (laptop lids,
hands) do not anchor text. One lip-level reading axis (68% down the
margin-expanded face box) is held for the shot, with taller blocks growing
around it. Shot boundaries are detector cuts plus large gray-map changes
between analyzed frames (same-set interview cuts the histogram test misses),
and smaller changes that stand out at least 8x from the frames on either side
(two dark shots of one set).
A main-face move greater than 12% of the frame or a 1.25x size change
re-anchors the line without changing side; only a cut or a clear opposite
majority held for two consecutive captions changes the side. Bodies and physical
objects are allowed beneath captions. Text/cards from hard or strong-cost
occupancy and platform safe areas remain hard exclusions. If a measured block
The block hugs the face: its inner edge sits just past the face margin (rounded
away from the face), like a speech bubble, rather than centred in the free space.
A large red key word is reduced on its own first (100% down to 50% of its
authored size) before the block is refitted. If the block still cannot fit
beside the face (support >=55% of authored scale, the key word >=50% of its
authored scale and at least 1.3x its support, everything >=4.5% frame height),
every block of that tracking epoch uses the shot's lower-center band (`epoch-side-fit-fallback`
for the blocks that would have fit), so captions never hop between the face side
and the bottom within one shot. Those blocks are refitted for the band from their
authored sizes rather than keeping a size shrunk for the pocket, so a punch word
never lands below its support size. Each fallback records why in
its sealed reasons (`redline:side-rejected:` no-confident-face, pocket-too-small,
face-overlap, outside-safe-area or occupancy). No grid or additional object model is used. Unsatisfiable placement exports
through the held lower-center fallback and records the reason as degraded.

**Emphasis.** Redline highlights the strongest measured acoustic word in every
spoken phrase, even when the phrase spans multiple visual blocks. A phrase ends
at sentence punctuation or a gap of at least 600 ms. Duration per estimated
syllable contributes 35%, pitch 35%, and RMS 30%. Duration and pitch receive
more weight because full-mix RMS can be dominated by music. Linear trends in
RMS dBFS and pitch peak versus word position are removed independently in each
phrase before robust residual normalization. Pitch uses 40 ms autocorrelation
windows at 10 ms intervals, an 80% detrended 90th-percentile peak and 20%
within-word rise. Missing pitch contributes neutral evidence. An acoustic
candidate needs reliable audio and at least 120 ms total or 80 ms per estimated
syllable. Two measured words leave no residual level/peak contrast after a linear
fit; duration and within-word rise still distinguish them.

The acoustic score is primary. The last content word of a phrase gets a 0.02
lead (the default English nuclear accent); semantic score breaks exact ties.
Function words, pronouns, degree words (including "pretty") and honorifics
(including "Mam") need at least a 0.10 acoustic lead over the best eligible
content word. An all-function phrase still receives one highlight. Repeated
stems, global accent budgets and accent spacing do not remove selected beats.
If a whole phrase has no usable acoustic interval, its best semantic content
word receives the accent with `stress:unavailable` recorded. Direct planning
without audio uses that same fallback. Other templates retain their policy.
Words with CTC alignment confidence below 0.1 cannot receive either measured
or fallback accents. A phrase whose every word lacks acoustic support remains
unaccented; semantic meaning must not certify uncertain speech over music.
Redline acoustic highlights run by default and do not require `--ai-audio`;
the optional caption-motion prosody adapter is a separate feature.

Source-track RMS and pitch can include music and overlapping voices: this is not
vocal source separation. Incorrect ASR words or uncertain alignments also limit
what the measurements can establish. Review the actual frames/audio alongside
the phrase table; the score is a deterministic stress estimate, not human ground
truth. A simple vowel-group estimate adjusts duration for syllable count and
can be inaccurate for names and non-English speech.

Hero size, rarity (at most 10% of blocks) and six-second spacing remain bounded.
Hero strength follows the selected acoustic score, including generic words;
normal accents cover every phrase. Word timestamps are unchanged, and the
selected color/geometry is sealed before replay.

**Segmentation.** The established greedy chunker runs unchanged. Redline adds
modals and clause-opening pronouns (`weak_boundary_words`) to the boundary
repair, so blocks do not end on "will", "can" or "you" when the next block
follows without a pause. After line fitting, a block that still ends on a
phrase-opening word (article, preposition, conjunction, "than", possessive) hands
it to the next block when that block still fits its rows and six-word budget
("your craving | for something you don't want"). Blocks are capped at four
words (`max_block_words`), split at the most natural break (pause,
punctuation; never after a phrase opener or inside a bound pair), and only when
both parts keep two words and stay on screen at least 0.45 s; otherwise the
block stays whole. An accent that ends its block and is spoken as a landing
(stress, a following pause or hero strength) becomes its own punch block when
both parts stay readable ("the power of | AMBITION"). Word objects and
timestamps never change and each word reveals at its own onset; no block is
lengthened, delayed or merged across a pause to meet a duration target.

**Readability.** Clean type: no outline, no optical glow and no backing panels;
the soft shadow separates text from the frame. Bounded shadow support is
resolved per block, so it never changes mid-caption. No Difference blending or color inversion.
Accent punctuation remains white.

**Motion.** Revision 8 support reveals retain their 40ms opacity entrance;
power words retain a 90ms eased scale pop from .96 to 1, without vertical motion.
Ordinary exports composite directly on their final frame clock, avoiding a
second FPS conversion that delayed captions on fractional-rate sources.
Reveal follows speech onset and source timestamps remain unchanged.

Resolved rows, fonts, colors, support, reveal and placement are sealed through
the normal CreativePlan path. Replay consumes approved execution and never
reruns this grammar or placement. No renderer primitive is added.

Validate structural work with template tests, save/load/replay, containment and
readability checks. `scripts/diagnostics/template_smoke.py` compares exact RGBA frame
and approved-state hashes on fixed portrait/landscape speech, with optional sealed
replay encoding. This does not establish ASR or inferred-placement quality.

## Sara (tscaps reference recreation)

**Status: DESIGN COMPLETE / CONDITIONAL ACCEPTANCE.** Revision 3 is frozen for
design; it is not production certified. Evidence and verdicts are recorded in
[`benchmarks/evaluations/captions/sara_rev3.json`](../benchmarks/evaluations/captions/sara_rev3.json).
Open conditions, both visible in the evaluation windows:

- ASUS block 7 ("You have the new...") remains `unverified:face-overlap`: the
  overlapping YuNet boxes are transient detections on hands and the laptop lid,
  not a face. Detector output is not suppressed; the block exports degraded and
  says so. Resolution belongs to a separate vision-quality evaluation.
- Smriti's second-speaker shot is verified clear of every detected card and
  face, but the text crosses the microphone arm and hands, which no current
  evidence detects. This is an unresolved composition limitation, not a safety
  verdict.

`sara` revision 3 recreates the Sara template of tscaps
(github.com/francozanardi/tscaps, `templates/sara`, MIT, commit 9a34f7e) with
the values of its `template.json` and `style.scss`. Nothing is redesigned; only
engineering needed to run on real speech is added.

**Typography.** Bundled IM Fell English Regular 400 (OFL, Google Fonts) for
every word, 4.92% of frame height (`4.92cqh`) in portrait, -0.048em tracking,
white, no outline. Landscape uses 6.86% of frame height: the V3 profile's
landscape/portrait height proportion (.060/.043) applied to the reference, so
1080p landscape text is about 74 px instead of 53 px. Selected words are lifted 1.4x in the same face and color (the
reference's `.emphasis/.accent/.entity` tags). Tags come from the existing
deterministic emphasis selection (threshold 11, at most 25% of blocks, 2 s
apart); tscaps assigns them with an LLM or by hand. Smart punctuation renders
curly apostrophes/quotes, ellipses and em dashes (display only).

**Glow.** CSS paint order is reproduced: a soft black shade at 50% (offset
0.084em, blur 0.238em), a grey `#6a6a6a` haze hugging the glyphs (0.159em), and
a black bloom (0.286em) on top; the reference blooms in the text color (white),
Sara's default is black at the same size and strength. CSS blur radii are two
standard deviations, so the Gaussian ratios are halved. In this mode glow
layers blur over a transparent canvas of their own color, so the bloom keeps
its color at its edges. Core glow, backing panels, adaptive edges and shadow strengthening are
disabled: the haze is the template's readability device.

**Segmentation and rows.** Blocks end at sentence or clause punctuation, then
hold 9-34 characters (greedy, no boundary scores, as tscaps runs locally).
Engineering guards for real speech (shared by Sara, Milo and Ezra): dotted
initialisms ("U.S.A.", "e.g.") end a clause only before a capitalised word and
honorifics ("Dr.") never do; a character cut prefers not to leave a
phrase-opening word ("the", "and") at a block end; and a block the next one
would replace within 0.35 s under the gap-free hold joins a neighbour when the
result stays within the character limit (a quick "No," no longer flashes for
a few frames).
Rows use the reference balanced-pixel-width splitter: the greedy row count at
60% of frame width (capped at three), then each split nearest an equal share of
the measured width, counting each word's half gaps as the reference's
inline-block margins do. Rows stack by CSS line box (`line-height: 1` over the
font's hhea metrics: .771/.229em ascent/descent).

**Motion and timing.** Each word fades from 0.65 to 1 over 160 ms with CSS `ease`
at its own onset; slots are reserved for the whole block, so text never
reflows. Readable initial opacity avoids delaying captions behind speech;
this timing correction differs from the reference's fade from zero.
A block holds until the next one when the gap is at most 1 s,
otherwise 1 s past its last word (`gap_free`). Word timestamps never change.

**Placement.** The text box's top edge sits at 62% of frame height,
horizontally centered (the reference alignment); this is Sara Classic, selected
with `--sara-placement-policy classic`. Revision 2 defaults automatic creative
Sara (CLI and Studio) to face-side placement, which moves the complete Sara
composition beside a reliable face, using Redline revision 8's facing-side,
lip-height and tracking/reset policy. Font, glow, 160ms fades, emphasis, rows
and scales remain authored; side fit never resizes or reflows. If any block in
the tracking epoch cannot fit, the epoch holds safe bottom-center. The
side pocket is measured from the held face's envelope; secondary
faces remain hard exclusions rather than moving that inner edge past them.
The anchor remains Redline's dominant initial face, not a verified active speaker.
When no reliable face exists, Sara uses the same fallback. An unavoidable
face/text conflict is recorded as degraded. As with Redline, a block too large
for the safe band and any placement error still export: the unchanged
composition holds one lower-center axis, marked degraded with its reason
(`measured-block-exceeds-safe-fallback`, `placement-error:<type>`); epochs
without a reliable face record `no-reliable-face`.

**Adaptive face-side rows (revision 3).** Before placement, each tracking
epoch with a reliable face keeps its authored rows when the epoch's largest
block fits the side pocket. Otherwise the same balanced-row split is re-run at
the widest budget that fits: the measured pocket, then 45%, 42% and 38% of frame
width when narrower. The budget excludes the measured glow/shade padding; the
fit uses the placement planner's own epoch and safety test. The facing
pocket is tried first, then the pocket behind the held face; one side holds for
the whole epoch. A wrap is rejected
when it needs more than three rows, a row overflows (one long word), or a block
of three or more words would leave a one-word row. Font size, roles, glow,
fades and timing never change. Epochs with no acceptable wrap keep authored
rows and the lower-center fallback. Every block seals a `sara-face-side:`
reason with the decision, face reliability, speaker evidence, side, pocket
width, row counts and measured box before/after (layout diagnostics only; no
emphasis consumer reads them). Revision 1 and 2 plans replay their sealed layouts.

**Speaker ambiguity.** When most of a block's frames hold two or more confident
faces, face-side placement requires the existing lip-motion resolver
(`resolve_active_speaker_v2`) to decisively name the held face's half of the
frame; face size is never treated as speaker evidence. Otherwise the epoch is
`ambiguous-speaker` and holds lower-center.

**Verified fallback.** A lower-center axis must pass safe bounds, confident-face
clearance and occupancy (burned-in cards, logos, text) for every block in the
epoch. If the normal band fails, the emergency band (55-90% of height) is
searched outward from its centre (`verified-emergency-band`). If no shared
axis verifies (it reserves the epoch's largest block against every block's
evidence), blocks recover individually: still centred, moving only
vertically within the emergency band, each run of consecutive blocks takes the
line nearest the shot anchor that verifies the longest run
(`shared-axis-rejected;verified-per-block-line:dy=<px>`). Only if a block has
no verified line does it export degraded, with
`unverified:<conflict>@x,y,WxH` in its fallback reason; placement errors export
as `placement-error:<type>;unverified:no-face-evidence`. Degraded output is never
reported as verified-safe. Transient YuNet boxes on hands or objects (seen on the ASUS
window) are still treated as faces: ignoring them would not make a position
verified, so such blocks stay unverified pending a separate vision-quality
evaluation.
A competing manual, spatiotemporal, CreativePlan replay, behind-subject or
Normal route keeps Classic by default and rejects an explicit face-side request.
Contextual planning (`--ai-creative`, on by default in the CLI) and the subject
palette never run for an explicit template, so they do not prevent face-side
placement.
Sara Classic uses the stable reading-line planner with the same evidence
policy: confident YuNet faces, hard/strong-cost occupancy, platform safe areas,
the smallest vertical shift on the centered axis and a two-block return. Moves
are recorded in sealed placement reasons.

**Known differences.** Text is shaped with Pillow, not a browser: kerning and
ligatures differ by about 1-2% of a word's width, so near-tie row splits can
fall on a different word. Word slots include glyph overhang beyond the advance
(for example a final "f"), so a few gaps are slightly wider. The final block
still trims at detected cuts. Full-bleed background planes (a desk detected as
a card) no longer move blocks; real burned-in cards and the platform safe area
still can. Shade and haze radii do not grow with a lifted word. Sara exports with
`frame_exact_output` (see [architecture](ARCHITECTURE.md)): on fractional and
variable-rate sources the default conversion would show each frame about
40-50 ms late.

**Readability.** The grey haze keeps text legible on dark and mid-tone
backgrounds; very bright busy imagery (a beach wallpaper behind text) is the
weakest case. Landscape deliberately departs from the raw reference scale
(see Typography), which rendered text about 11 pt tall on a phone.

Reference comparison renders the same words and lifted-word tags through the
real tscaps engine (`@tscaps/engine` built from the pinned commit, Chrome via
Playwright) and compares frames at matched timestamps. tscaps is an external
tool; it is not a repository dependency.

## Milo (tscaps reference recreation, experiment)

Recreates tscaps `templates/milo` (MIT, commit 9a34f7e: `template.json`,
`style.scss`) on the CreativePlan pipeline. Owner module:
`style/anchor_word_treatments.py`; preset `MILO`; motion preset
`milo_entrance`.

- Type: Lobster (OFL, bundled) at 3.5% of frame height in portrait with
  synthetic bold (Lobster ships one weight; the reference requests 600, which
  Chromium fakes by stroking the outline 1/24 of the size wide at 9 px, easing
  to 1/32 at 36 px and above, half on each side) and a `0 .04em .22em` black
  70% shadow. No outline, glow or backing. Landscape uses 4.88% of frame
  height: the V3 profile's landscape/portrait proportion (.060/.043), as Sara
  and Ezra; the raw 3.5cqh reads too small on landscape video.
- Anchor word: always the block's last word, when the block has 2+ words and
  it has 3+ characters. Anton, upper case, `clamp(2, 27 / chars, 4.5)` em, white
  with a per-word difference blend (`ResolvedWordStyle.blend_mode`), so the
  letters show the inverted video. Revision 3: the anchor keeps the template's
  soft black shadow on the normal layer, so inverted letters keep a dark edge
  on mid-grey video where the inversion alone turns grey (the reference has
  no anchor shadow). Small words share one size,
  `clamp(.3, clamp(2L, 27, 4.5L) / (block chars - L), 1)` em, wrap within the
  anchor's width and are spread across it (`justify` rows); each row uses its CSS
  line box (`line_box_em`, line-height 1.1 small / .95 anchor). Other blocks are
  one plain centred Lobster row with .2em gaps that never wraps (scaled only
  to fit the safe area). A row containing one word has a minimum authored size
  of 4.5% of frame height, including a single small support word above the anchor.
  Small words never go below .7em (revision 3, both orientations; revision 2
  applied this in landscape only): below it they keep .7em and wrap into
  balanced rows within the anchor width (`anchor-word:min-small`), where the
  reference's .3em floor left top-line words about 1% of the frame tall.
- The difference blend is always on: the anchor always shows the inverted
  video, and the readability pass adds no adaptive shadow, edge, backing or
  solid-fill fallback (the constant anchor shadow above is part of the look) (the shadow and the blend are the template's own
  readability device), so the look never switches per word or shot.
- Segmentation: clause punctuation then at most 35 characters; trailing
  `. , ; : …` removed for display; gap-free 1 s hold; the whole block shows at
  its start.
- Motion: ordinary blocks rise .1em from .5 opacity over 250 ms. The first
  block and any block after a 1 s speech gap slide instead: small words from
  1.5em left, the anchor from 1.5em right (of each word's own size), 400 ms.
- Placement: the reading-line planner with the segment top at 60% of the
  height, moving only for verified conflicts, inside platform safe areas.
  Final geometry approval measures the settled block only
  (`fit_rest_only`), so the off-safe-area entrance is clipped by the frame
  instead of shrinking the caption.

Revision 2, landscape only (portrait output is frame-identical to revision 1):

- Face-side composition (`landscape_face_side`,
  `anchor_word_treatments.plan_anchor_word_face_side`): per shot epoch of the
  existing fixed-composition face-side planner (Redline/Sara evidence, shot
  stability, face clearance, occupancy exclusions, motion reservation), the
  whole measured composition goes beside the face at 1, .9 or .8 uniform scale
  when every block of the epoch fits; otherwise the epoch keeps the revision 1
  reading line. Each block records `milo:face-side:<scale>` or
  `milo:reading-line:<reason>`.
- No active-speaker evidence exists in this pipeline, so an epoch with more
  than one confident face (`multiple-faces`) keeps the reading line rather than
  assuming the largest face speaks.
- Entrance travel is reserved toward the face (small words from the left when
  text is right of the face, the anchor from the right when it is left of it);
  travel toward the frame edge is clipped by the frame, as in the reference.
- Portrait: em-relative entrance travel stops at the platform safe area, so the
  anchor never slides under the right-hand action buttons.
- A face-side epoch is refused (`anchor-contrast`) when the difference-blended
  anchor would sit on mid-grey (|255 - 2B| < 64 over more than 40% of its row,
  and 15 points worse than the reading line): a white difference anchor turns
  grey there.

Status: revision 2 is DESIGN COMPLETE with CONDITIONAL ACCEPTANCE after
review of the five comparison sheets (2026-10-10); it is not certified for
unrestricted production. Face-side coverage must not be raised for the metric's
sake; the conservative placement and contrast decisions are part of the
accepted design. Known limitations on the review clips:

- Tom close-up keeps the reading line: beside the face the white difference
  anchor would sit on the mid-grey wall and lose contrast.
- Tom wide keeps the reading line: two people are in shot and no reliable
  active-speaker evidence exists.
- Milo's roughly 12em composition, entrance travel and difference blend need
  more room and contrast than Redline's short blocks, so face-side coverage is
  naturally lower than Redline's.
- Milo has no exit animation (blocks cut at their gap-free hold, as in the
  reference); every settled state stays inside the frame, and entrance travel
  toward the frame edge is clipped by the frame.

Deviations from the reference, all deliberate: slides start at .5 opacity
(sampler speech policy) instead of 0; the anchor's -.01em tracking is not
applied; the shadow uses one offset on both axes; production safe areas can
shrink very wide anchors in portrait (about 20% for a 6-letter word on
720x1280) and lift blocks off the platform bottom band; verified conflicts can
move a block.

Evaluation: `benchmarks/evaluations/captions/milo_rev1.json` and
`milo_rev2.json`; renders under
`benchmarks/generated/milo/` (ignored). Exit: PROMOTE into
`LAUNCH_TEMPLATE_IDS` after human review of those renders against tscaps
references, otherwise DELETE the entry, preset, motion preset and treatment.

## Ezra (tscaps reference recreation, experiment)

Recreates tscaps `templates/ezra` (MIT, commit 9a34f7e: `template.json`,
`style.scss`) on the CreativePlan pipeline. Owner module:
`style/isolated_word_treatments.py`; preset `EZRA`; motion preset
`ezra_entrance`. Portrait is the reference; revision 2 changes landscape only
(see below).

- Type: Inter Regular (bundled 28pt optical cut; Chrome's automatic optical
  size clamps to the axis maximum at these sizes) at 3.6% of frame height in
  portrait and 5.02% in landscape (revision 2, see below),
  `#f5f0d0`. Every word carries `0 .03em .25em` black over a wide
  `0 0 .5em` black haze at 21.25%; no outline, glow or backing.
- Segmentation: sentence punctuation only (a bare tscaps `boundary` splitter
  defaults to sentence mode), then 6-35 characters; gap-free 1 s hold.
- Isolated word (`isolated-word` line splitter): the latest word, never the
  first, with 4+ letters that stays on screen 0.8 s from its onset to the
  block's held end (else 0.6 s). It stands alone on the second line in
  Playfair Display ExtraBold, sized `clamp(1.2em, 86cqw / its width em, 2.1em)`
  and carried as the caption's primary span; the words before and after form
  the first and third lines. The third line ends where the big word ends when
  narrower. Without a qualifying word the block is one line.
- Rows: left-aligned on the segment's left edge, each word's .08em
  inline-block margin as the row indent (`ResolvedCaptionLine.indent_em`), CSS
  line boxes (Inter at line-height 1.1; the big line trimmed to cap height and
  baseline) and .1em margins around the big line (`gap_after_em`). Small lines
  wrap at 88% of the frame width, or before the widest platform right inset in
  portrait.
- Placement: the reading-line planner with the segment's top-left at 6% of the
  width and 55% of the height (`reading_line_left`), moving only vertically
  for verified conflicts. Only the platform's left inset bounds the left edge.
- Motion: each word enters at its own onset. Small words scale from 1.05
  (bottom-left origin in the reference) over 120 ms; the big word slides in
  from one frame width to the left (`dx_frame`) over 200 ms; both
  `cubic-bezier(.25, .46, .45, .94)`. Frame-relative travel is not reserved by
  placement; it is clipped by the frame, and final geometry approval measures
  the settled block only.

Revision 2, landscape only (portrait output is unchanged):

- Size: 5.02% of frame height, the V3 profile's landscape/portrait proportion
  (.060/.043) applied to the reference, as for Sara; the reference's 3.6cqh is
  about 39 px at 1080p and unreadable at phone size.
- Face-side composition (`landscape_face_side`,
  `isolated_word_treatments.plan_isolated_word_face_side`), with Milo
  revision 2's evidence policy: per shot epoch of the shared fixed-composition
  face-side planner (shot stability, face clearance, occupancy exclusions,
  motion reservation), the whole measured composition goes beside the single
  confident face when every block of the epoch fits, first with the reference
  wrap and then with the small lines wrapped at 40%, 34% or 28% of the width
  (sizes never change). Otherwise the epoch keeps the bottom-left reading line
  of revision 1. Accepted blocks share the top-left corner of the epoch's
  verified largest box (the planner would centre each block in it), so line
  starts never jump within an epoch. Each block records
  `ezra:face-side[:wrap=<ratio>]` or
  `ezra:reading-line:<reason>` (`no-reliable-face`, `does-not-fit-beside-face`,
  `multiple-faces`, `degraded`).
- The small words' 1.05 entrance scale is reserved toward the top and right;
  the big word's frame-wide slide is not reserved and is clipped by the frame,
  as in the reference. A block right of the face slides in from the right edge
  instead (`mirror_frame_travel`), so the entrance never crosses the speaker.

Deviations from the reference, all deliberate: entrances start at the
readable-onset opacity (.5) instead of 0; word scaling uses the renderer's
origin, not the bottom-left corner; shadow and haze radii follow the base size,
so the big word's are smaller than the reference's; final geometry approval
keeps shadow support inside the platform left inset, which moves portrait
blocks about 1.5-2% of the width right on 720-wide clips.

Evaluation: `benchmarks/evaluations/captions/ezra_rev1.json` and
`ezra_rev2.json`; renders under
`benchmarks/generated/ezra/` (ignored). Exit: PROMOTE into
`LAUNCH_TEMPLATE_IDS` after human review of those renders against tscaps
references, otherwise DELETE the entry, preset, motion preset and treatment.

## Pastor (experiment)

Owner module: `style/stressed_headline_treatments.py`; preset `PASTOR`;
palette `PASTOR_YELLOW`; motion preset `pastor_pop`. The look follows the
Pastor row of the project's caption-style comparison sheet; the headline motion
borrows Submagic's newer Hormozi entrance. It is not a frame-matched
reference recreation.

- Speech grammar is Redline revision 8's: segmentation (weak boundary words,
  four-word blocks, released hanging words), acoustic phrase stress
  (`apply_redline_phrase_stress`, including its `stress:unavailable` semantic
  fallback), the landing punch split and onset-locked per-word reveal (no
  perceptual offset) for support words. Word objects and timestamps never
  change.
- Headline timing (revision 2, chosen in review): the headline pops in on its
  block's first onset, even before it is spoken, so every block shows its big
  word for the whole block (`primary_at_block_start`, applied by
  `keyframe_sampling.animate_caption_states`). Support words keep their
  spoken onsets.
- Every block has a headline (revision 2). It leads with the block's stress
  winner when that is a content word; otherwise with the block's strongest
  content word (measured word prominence, then length). Function words
  (articles, pronouns, auxiliaries, prepositions, fillers) never headline;
  weak words such as "anyone", "everything", "new" or "first"
  (`WEAK_HEADLINE_WORDS`) do only when the block has no content word. One
  adjacent word joins when both are eligible, at least one is a content word
  and together they have at most 14 letters ("BREAK HABITS", "FIRST CAR"). A
  pair that would fall below twice the support size drops its companion back
  to support. Redline's rare hero blocks (10%, 6 s apart) are labelled `HERO`
  and sized like every other headline.
- Filler: a block with no eligible word ("that we,", "I can say,") joins the
  following block's support (else the previous block's, preferring a
  neighbour with a headline) across a pause of at most .6 s while the merged
  block stays at most 7 words (`pastor:merged-filler`). Filler that cannot
  merge stays alone as support only.
- Headline size: bundled Anton, upper case, always full `#F2E14C`, fitted so
  the headline row spans 85% of the frame width in portrait (50% in
  landscape, revision 3), never wider than the platform-safe canvas and never taller than
  15% of the frame height (short words are height-capped). In portrait the
  canvas is the platform action-rail inset (12% each side with no
  `--preset`), not the generic 15% portrait margin, so the widest headline is
  about 76% of the width. It sits on its own upper row and is the caption's
  primary span.
- Support: every other word, in spoken order, beneath the headline (.3em
  gap) in bundled Montserrat SemiBold at 1.4x the revision 1 size
  (`font_size_multiplier=.9`; 1.3x larger again in landscape,
  `LANDSCAPE_SUPPORT_GROWTH`, revision 3), lower case (display only, via
  `ResolvedWordStyle.lowercase`, preserving the pronoun `I` and its contractions),
  near-white soft yellow `#FBF4D2`. Support before and after the headline uses
  separate rows so disconnected parts of a phrase cannot read as one sentence. Support
  wider than the canvas wraps into two balanced rows; a too-wide headline
  shrinks on its own (down to 50%) before the whole block shrinks.
- Readability: a slight soft shadow; no outline, glow or backing. Contrast uses
  Redline's large-display policy.
- Placement: the reading-line planner with the block's top edge at 7% of the
  height, clamped inside the platform safe area (12% with no `--preset`, 8% for
  TikTok/Shorts), moving only vertically for verified
  face/occupancy conflicts. The authored edge is held using each block's actual
  measured size (below-face blocks hold their bottom edge and face-side blocks
  their centre); the final position stays held until a scene cut or a verified face/source-text
  conflict, including after landscape face-side adaptation. Any overlap above 1% of a confident face box is a
  conflict (`reading_line_face_overlap`; other reading-line templates keep the
  planner's 20%), so in portrait the block drops below a face in the top band.
  When every position on the line conflicts (a close-up whose face fills the
  band), the shot-locked line takes the position covering the least face area
  among those without hard occupancy (`<conflict>-least-bad`, degraded), not
  the top line over the forehead. Hard occupancy still outranks the face: a
  block spanning a cut from a shot whose burned-in text forbids every lower
  position keeps the clear top line even if it covers the face after the cut.
  Filler and headline stay in one block; the support rows are lower in frame
  only within it.
- Landscape (`landscape_face_side`,
  `stressed_headline_treatments.plan_stressed_headline_face_side`): a shot
  epoch whose top-line blocks a face pushed off (a `face-occlusion` shift, the
  line held after one, or a close-up: no conflict-free position on the line
  while a face is present; occupancy shifts do not count) goes beside the
  speaker instead of dropping over the body. It uses the shared
  fixed-composition face-side planner (shot epochs, facing side else the
  opposite side, face clearance, occupancy exclusions, `pastor_pop` motion
  reserved in headline em), refitting every block of the epoch to 45%, 40% or
  34% of the frame width. The epoch moves only when every block fits beside
  the single confident face, support keeps at least 90% of its size and the
  headline stays at least twice the support. Otherwise it keeps the reading
  line. In a close-up epoch support may shrink to 60% of its authored size
  at any width; if it still does not fit, it tries 28% down to 18% of the
  frame width in 1% steps, shrinking every role of the block together, never
  below the readable type floor (`font-below-readable-floor`). If nothing
  fits beside the face, the planner's verified lower band (clear of faces and
  source text) is used at the same limits (`pastor:close-up-band`). The
  headline keeps twice the support, or its authored ratio when a long
  height-capped headline was already closer. A block whose frames hold two
  confident faces (typically one spanning a cut into a wide shot) keeps the
  reading line on its own (`pastor:reading-line:ambiguous-speaker`) rather
  than holding its whole epoch off the speaker's side. Each block records
  `pastor:face-side:width=<ratio>` or `pastor:reading-line[:<reason>]`.
  Portrait is unchanged.
- Persistent source text uses the shared sampled-luma occupancy detector,
  including burned-in subtitles and overlay cards. Unsampled brief overlays
  remain a detection limit; infeasible face/text layouts report degraded placement.
- Motion (`pastor_pop`): each headline word scales .7 -> 1.04 -> 1 at full
  opacity (the yellow is never dimmed) while rising .35em with a slight
  upward overshoot, 220 ms from the block's first onset; support words fade from .65
  over 80 ms. The headline row renders above earlier-spoken support, so the
  sampler maps the caption's primary span to rendered word order
  (`keyframe_sampling._rendered_primary_span`; revision 1 popped the wrong
  words when the headline was not spoken first). Final geometry approval
  measures the settled block (`fit_rest_only`); the plan exports frame-exact.
  Word spacing is 1.3x so two headline words stay apart through the
  overshoot (a 1.08x peak ran them together).

Exit: PROMOTE into `LAUNCH_TEMPLATE_IDS` after the template-window benchmark
and human review, otherwise DELETE the entry, preset, palette, motion preset,
treatment and `lowercase` role.

## Glow script (VEED reference recreation, experiment)

Recreates VEED's automatic "glow + script word" captions from the unedited
export `benchmarks/veed_outputs/tom_holland_social_anxiety_01.mp4` (VEED's
preset name is not identified). Owner module:
`style/script_word_treatments.py`; preset `GLOW_SCRIPT`.

- Type: Inter Bold (bundled 28pt cut), white, -.045em tracking and .8 word
  spacing, at 6.1% of frame height in landscape (matched to the reference's
  line widths) and 4.5% in portrait (readable at phone size). No outline (a
  white stroke made the type read too heavy); a black glow is the only
  support: a centred shade (0.24em CSS blur, 59%), a black halo (0.14em,
  71%) and a wide black bloom (0.3em, 59%). No backing, and no adaptive shade,
  edge or backing from the readability pass (as Sara), so support never
  switches on for some words only. The reference blooms in white; black reads
  on bright and dark frames alike.
- Segmentation: sentence or clause punctuation, then at most 26 characters and
  5 words per block, one centred line (two rows beside a face in landscape,
  up to three in portrait, see below); gap-free 1 s hold.
- Script word: every block of two or more words sets one word in Pinyon
  Script at 2em on the same baseline, carried as the primary span: its first
  short adverb or quantifier ("all", "only", "just", "sort", ...), as the
  reference does, else its most stressed spoken word (the shared speech
  prominence scores), else its longest content word. Candidates have 2-9
  letters and are never articles, conjunctions, short prepositions or
  pronouns; single-word blocks stay plain. (The reference lifts about one
  block in five; that read as too few highlights.) The script word keeps .25em of
  clear air on each side (`ResolvedWordStyle.space_em`; body words sit .14em
  apart), so its hairlines never touch the body type. Each block records
  `script-word:resolved` or `script-word:plain`.
- Placement, landscape: Sara/Redline's face-side policy
  (`landscape_face_side`, `script_word_treatments.plan_script_word_face_side`).
  Per shot epoch of the shared fixed-composition planner, the line goes beside
  the single confident face, facing side first; when the epoch's widest line
  does not fit, every block wraps into two balanced centred rows within the
  pocket, or three when the script word needs a row of its own (never a
  one-word body row; .35em extra above a lower script row). Type
  never shrinks. Otherwise (no reliable face, two faces in shot, or no fit)
  the epoch keeps the frame-centred line at 50% of the height, which steps off
  a detected face. Each block records `glow-script:face-side[:rows=2]` or
  `glow-script:reading-line:<reason>`.
- Portrait rows: a line wider than the text area (frame width less the
  platform side insets) wraps into two balanced centred rows, or three when
  the 2em script word needs a row of its own; only the script word may stand
  alone on a row.
- Placement, portrait: the line centred at 50% of the height over the
  speaker's face column (`reading_line_face_column`): the median centre of the
  one verified face in most of the block's frames, held until it moves 6% of
  the width. It may overlay that face, as in the reference; only occupancy
  conflicts move it. Without one verified face it centres on the frame.
- Motion: body words pop in on their onset (no fade or scale); the script word
  fades in over 70 ms. The whole line clears at the next block.

Deviations from the reference, all deliberate: landscape lines sit beside the
face instead of over it, as Sara and Redline do; the script word keeps clear
air instead of overlapping its neighbours; the line is laid out at its final
width, so it does not re-centre when the script word arrives; Pinyon Script
(chosen for this template) replaces VEED's thinner monoline script; the halo
and bloom are black instead of white.

Evaluation: `benchmarks/evaluations/captions/glow_script_rev1.json`; renders
under `benchmarks/generated/glow_script/` (ignored). Exit: PROMOTE into
`LAUNCH_TEMPLATE_IDS` after human review against the VEED export, otherwise
DELETE the entry, preset and treatment.

VEED glow script uses the clause chunker's shared 0.35-second display-duration
guard. A block that the next block would replace sooner joins a neighboring
block within the character budget and the one-second hold-gap limit. The guard
runs again after the word-count split, which can otherwise recreate a flash.
Words and speech timestamps never change.

## Lime card (VEED reference recreation, CLI-only experiment)

Recreates VEED's "lime card" captions from VEED's unedited export of
`assets/inputs/smriti_mandhana_emotions_interview_clip.mp4` (1282x720, 30 fps),
measured frame by frame. Owner module: `style/keyword_card_treatments.py`;
preset `LIME_CARD`; branch `codex/veed-lime-card-experiment` only.

- Phrases break at sentence ends and a 30-character / 5-word budget, crossing
  commas as VEED does ("things, okay?", "clearly, you wanted to win"). A
  phrase shown under 0.8 s (`min_block_seconds`) joins a neighbour in the
  same sentence, so cards hold about as long as VEED's (~1.2 s).
- Split caption. Each block's opening word goes on the card, two words when
  the first has at most three letters or is a weak function word ("have",
  "because") and carries no punctuation ("and you're", "i'm sure",
  "of course,"); the rest of the block is the subtitle line. The
  card shows them lower case with their punctuation; they leave the subtitle
  line, which is re-centred. This rule reproduces 24 of VEED's 26 cards.
- Subtitle line: plain white Inter Regular, one line, no shadow, outline or
  backing; it appears whole and cuts out with its phrase. Like VEED's it never
  moves: the card treatment lays it out after placement and readability, on
  one baseline 89.9% down the frame, centred, at the template's fixed size
  (landscape 9.1% of the frame height, VEED's Inter x-height of 4.7%), shrunk
  only if a phrase would pass 90% of the frame width. Placement's face/hand
  avoidance and per-block readability backing do not apply to it.
- Card: lime `#95FE1A` rectangle, text `#161616` Inter Medium Italic. The text
  spans the card (4.4% em padding) up to 77.5% of the frame width; the card
  is 1.05 em tall with the baseline 70% down, capped at 52.4% of the frame
  height, centred, and scaled about the point VEED keeps fixed (20% down the
  largest card, which spans 11.1-63.5% of the height).
- Motion: the card text appears first, dark, with the subtitle line; 0.15 s
  later the lime rectangle wipes in from its right edge (quadratic ease-out
  over 0.136 s, sliding 5.8% of the frame width into place); card and subtitle
  cut out with the phrase. Block timing follows ASR onsets rather than VEED's
  ~0.4 s caption lag.
- The card is always drawn behind the speaker; letters they cover are hidden,
  as in VEED. Without video analysis it is drawn in front. The matte is
  computed on every output frame at full resolution
  (`_1_understanding/person_matte.py`), not from the 160 px sampled analysis
  maps. The plan seals compositor `person_matte_backend="sam2"`:
  SAM 2.1 Hiera-L video tracking, prompted by YOLO's person boxes at the first
  frame of each analysed shot (and again if the track is lost), with the
  outline redrawn by BiRefNet matting on a 1024 px crop and small edge-band
  changes smoothed over time. Foreground BiRefNet finds touching the tracked
  person (the microphone and its arm, a mug) joins the matte, so it stays in
  front of the card as in VEED; SAM alone tracks the person without them. It needs the `person-matte` extra and local
  weights `assets/models/sam2.1_hiera_large.pt` (Apache-2.0) and
  `assets/models/BiRefNet-matting/` (MIT, Hugging Face
  `ZhengPeng7/BiRefNet-matting`); without them the export fails rather than
  silently using another matte. The compositor's own default, `yolo` (bundled
  YOLO segmentation at 640 px, edges snapped by a guided filter), remains for
  other callers. MatAnyone (non-commercial S-Lab licence) and RVM (GPL-3.0)
  were ruled out for product use.
- Matte evidence (Smriti clip, `benchmarks/generated/2026-10-23/lime-sam2-matte`,
  ignored): against `yolo`, `sam2` cuts edge flicker on static pixels by ~40%
  and the alpha transition width by ~60% and removes YOLO's dark hair halo,
  at ~1.2 s per 1886x1060 frame on an RTX 3050 Laptop (4 GB; ~2.3 GB peak)
  against ~0.18 s (measured before foreground objects joined the matte).

Known differences: VEED's card font is not bundled (its italic "f" descends
and its proportions differ), so card heights relative to the text differ for
some words; VEED leaves some phrases without a card for reasons not visible in
the export, while every block here has one. Each card's decision is sealed in
the plan's `keyword_cards` safety record.

Evaluation: `scripts/benchmark/evaluate_keyword_card.py` against the
frame-aligned VEED export; evidence under `benchmarks/generated/<date>/lime-*`
(ignored). Exit: PROMOTE after founder review, otherwise DELETE the entry,
preset, treatment module, `card_states` support and evaluation script.

## Keyframe motion (experiment)

`motion/keyframe_motion.py` describes motion as data: easing, keyframe tracks
on caption, line or word scope, speech-clock anchors, recipes ported from the
tscaps animation library, and presets (`kinetic_punch`, `soft_editorial`,
`line_rise_typewriter`). `_4_layout/keyframe_sampling.py` samples a preset on
the compositor's overlay clock (`compositor.overlay_frame_clock`) into
frame-aligned states that keep the layout's geometry and word onsets.

A template opts in with `CaptionTemplateSpec.keyframe_motion`. Only the
experiments `milo`, `ezra` and `pastor` do; every other template keeps its
layout reveal and exports bit-identically. For that template the pipeline
reserves the preset's motion extent in face-side placement, re-animates the
layout states before contrast/readability approval, and saves
`frame_exact_output` in the plan so fractional-rate sources composite on their
exact rate (replay uses the same clock).

Speech policy enforced by the sampler: a word is drawn from the frame the
export gives its reveal time, its composed opacity never starts below 0.5, and
numbers and emphasis words are never partially typed. Tracks may target the
last word (`last_word`/`non_last_word`) and may apply only to breathing points
(first caption, or after a 1 s speech gap) or only to ordinary captions
(`KeyframeTrack.when`); exclusive tracks are checked separately.

Exit condition: promote into a launch template revision after the
template-window benchmark and a human review pass; otherwise delete the entry.
