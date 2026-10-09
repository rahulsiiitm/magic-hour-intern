# Current caption templates

NORMAL is a product mode. CREATIVE supports six manual templates. Auto Designer
is not implemented. Classification supplies context, not manual design selection.
The public renderer-generation selector has been removed.

| ID | Grammar | Status |
|---|---|---|
| `normal-subtitle` | Restrained body typography and conventional safe placement | Normal mode |
| `inline_accent` | Inline typography with bounded active-word accent | Draft |
| `serif_rail` | Measured separated support/headline groups and subject-aware rail | Draft |
| `stacked_condensed` | Condensed stacked block, whole-caption reveal, difference blending | Draft |
| `handwritten_hero` | Handwritten body with rare lime display-script HERO | Draft (revision 3) |
| `redline_kinetic` | Subject-aware placement, kinetic support/hero treatment and red accent | Revision 8 face-side placement, constant dark edge, restrained emphasis |
| `monochrome_microtype` | Quiet small typography and measured polarity protection | Draft |
| `redline_keyframe_motion` | Redline revision 8 plus the `kinetic_punch` keyframe motion preset | Experiment, not in the Studio list (see Keyframe motion) |

`style/template_registry.py` owns identity, revisions, placement vocabulary,
composition and motion. `style/caption_style_presets.py` supplies font/style
primitives. `style/template_adaptation.py` applies bounded emphasis and grammar;
specialized treatment modules own measured group planning. The compiler records
the selected identity/revision in CreativePlan.

Status is documentation, not runtime behavior: Draft templates keep their
implementations, tests, catalog entries and sealed CreativePlans unchanged.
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

## Handwritten production roles

`handwritten_hero` revision 3 is a Draft template. Its earlier six-window
phrase-ranking and production replay review remains engineering evidence, not
product acceptance. This note does not change the revision or its behavior.
BASE uses bundled Kalam Regular (400), white, at the resolved body scale.
ACCENT keeps Kalam with a bounded 1.45 relative focal scale and lime emphasis.
Only HERO uses bundled Dancing Script Bold (700), lime `#ADFF00`, at 2.484
relative scale with .95 Kalam support. These are the selected all-handwritten
composition-proof roles; no synthetic weight is used. Natural display casing is
preserved. Whole-block fitting may reduce authored scales together, preserving
relative hierarchy. Face-pocket fitting must retain at least 75% of authored
scale and a 24px minimum; script HERO retains a minimum 2.0 base-relative scale
unless its original measured canvas fit is already smaller. If no safe pocket
can preserve these bounds, the original fitted group uses safe fallback.
The existing 70ms opacity reveals remain unchanged.

Meaningful semantic spans are constructed before token focus is chosen. Existing
phrase extraction supplies domain, quantity and idiom candidates; bounded lexical
compound, verb-particle and proper-name structure preserves cohesive units.
Candidates retain independent semantic, structural and dedicated acoustic evidence.
Combined prominence and inherited hero scores never count as acoustic evidence.
Repetition requires meaningful context; acknowledgements cannot earn a beat from
repetition or loudness alone. Acoustic evidence strengthens eligible meaning.

The smallest meaningful visual span is selected after phrase ranking. Domain,
compound and action units remain intact; a recognized idiom can expose its explicit
focal cue. ACCENT spans contain at most three tokens. Script HERO spans contain at
most two, and contextual/domain eligibility alone remains below the HERO threshold.
Strong blocks occupy at most 35%, with no adjacency and a 1.4s gap; script HERO
blocks occupy at most 15%, with a 6s gap. These are caps, not quotas. Inline body,
clean focal rows and script above/below/between support use the existing measured
fitter. Speech words, timings and established segmentation are unchanged: chunk
measurements retain the template's prior font roles, while final layout measures
the approved roles. Selection and resolved execution are finalized before replay.

Handwritten alone opts into 4.5%-of-short-side detected-face clearance, full
visible-interval evidence, existing lower-interior anchors and safe reading-zone
retention. Reliable single-face direction prefers the existing FACE_LEFT/FACE_RIGHT
reading zones. Full groups reflow before placement; insufficient face evidence or
unsafe side space uses conventional safe fallback. Black edges are disabled before
finalization; 4.5:1 sampled contrast, shadows and emergency backing remain enabled.
Backing padding/radius are .04/.05 relative to font size. Finalized plans persist
all resolved roles, geometry and support; historical revision 2 plans retain their
original appearance. Source subtitles/graphics and false detector boxes remain
known evidence limits. No renderer or CreativePlan schema change is introduced.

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
between analyzed frames (same-set interview cuts the histogram test misses).
A main-face move greater than 12% of the frame or a 1.25x size change
re-anchors the line without changing side; only a cut or a clear opposite
majority held for two consecutive captions changes the side. Bodies and physical
objects are allowed beneath captions. Text/cards from hard or strong-cost
occupancy and platform safe areas remain hard exclusions. If a measured block
The block hugs the face: its inner edge sits just past the face margin (rounded
away from the face), like a speech bubble, rather than centred in the free space.
A large red key word is reduced on its own first (100% down to 50% of its
authored size) before the block is refitted. If the block still cannot fit
beside the face (support >=55% of authored scale, the key word at least 1.3x its
support, everything >=24px), that block alone uses the shot's lower-center band
and the next block tries the speaker's side again. Each fallback records why in
its sealed reasons (`redline:side-rejected:` no-confident-face, pocket-too-small,
face-overlap, outside-safe-area or occupancy). No grid or additional object model is used. Unsatisfiable placement exports
through the held lower-center fallback and records the reason as degraded.

**Emphasis.** Focus defaults to the phrase's last eligible content word (English
end focus: "the power of AMBITION"). Quantities and contrast/negation cues
override it; topic lexicons (emotional, technical, emphasis words) only make a
word eligible. Measured acoustic stress overrides both only when an eligible
word's `acoustic_score` is at least .60 and .08 above the default ("DOUBLE 16
inch"); the combined prominence score is not acoustic evidence. Degree words and
honorifics (pretty, same, exact, Mam) never take focus. Generic labels stay
below the strong threshold. The eligible score floor is 7. Power words a human editor reliably highlights
(win, power, dream, love, never, everything, home, family, brain, money...;
`REDLINE_POWER_WORDS`) are eligible at score 9 but do not move focus inside a
phrase. Because blocks are 1-4 words, up to half of them may carry red, spaced
by onset time (at least 1.0 s apart) rather than by block adjacency.
Genuine measured acoustic stress strengthens the selected meaning itself;
inherited neighboring scores and combined prominence are not acoustic evidence.
Existing semantic support (.70 or higher) with acoustic support (.53 or higher)
may meet the eligibility floor. Loud fillers remain excluded. A word family
already in red ("ambition"/"ambitious", "crave"/"craving") is not accented
again; the block's next-best word may carry the accent instead ("the POWER of
ambition"). A local LLM (Qwen2.5-1.5B) was evaluated for word choice and
rejected: it skipped most captions and misassigned words; selection stays
deterministic. Hero budget and
recovery rules are unchanged. Known limit: noun-noun compounds can take end focus where
English stresses the first element ("nerve CELLS"); no part-of-speech model is
used.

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
Reveal follows speech onset and source timestamps remain unchanged.

Resolved rows, fonts, colors, support, reveal and placement are sealed through
the normal CreativePlan path. Replay consumes approved execution and never
reruns this grammar or placement. No renderer primitive is added.

Validate structural work with template tests, save/load/replay, containment and
readability checks. `scripts/diagnostics/template_smoke.py` compares exact RGBA frame
and approved-state hashes on fixed portrait/landscape speech, with optional sealed
replay encoding. This does not establish ASR or inferred-placement quality.

## Keyframe motion (experiment)

`motion/keyframe_motion.py` describes motion as data: easing, keyframe tracks
on caption, line or word scope, speech-clock anchors, recipes ported from the
tscaps animation library, and presets (`kinetic_punch`, `soft_editorial`,
`line_rise_typewriter`). `_4_layout/keyframe_sampling.py` samples a preset on
the compositor's overlay clock (`compositor.overlay_frame_clock`) into
frame-aligned states that keep the layout's geometry and word onsets.

A template opts in with `CaptionTemplateSpec.keyframe_motion`. Only the
experimental `redline_keyframe_motion` does; every other template keeps its
layout reveal and exports bit-identically. For that template the pipeline
reserves the preset's motion extent in face-side placement, re-animates the
layout states before contrast/readability approval, and saves
`frame_exact_output` in the plan so fractional-rate sources composite on their
exact rate (replay uses the same clock).

Speech policy enforced by the sampler: a word is drawn from the frame the
export gives its reveal time, its composed opacity never starts below 0.5, and
numbers and emphasis words are never partially typed.

Exit condition: promote into a launch template revision after the
template-window benchmark and a human review pass; otherwise delete the entry.
Known limit: the `kinetic_punch` pop does not fit the reserved lower band for
most portrait ASUS captions, which then fall back to the degraded band without
a reservation.
