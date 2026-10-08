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
| `redline_kinetic` | Centered reading line, kinetic support/hero treatment and red accent | Final candidate (revision 8); founder approval pending; revision 7 rejected |
| `monochrome_microtype` | Quiet small typography and measured polarity protection | Draft |

`style/template_registry.py` owns identity, revisions, placement vocabulary,
composition and motion. `style/caption_style_presets.py` supplies font/style
primitives. `style/template_adaptation.py` applies bounded emphasis and grammar;
specialized treatment modules own measured group planning. The compiler records
the selected identity/revision in CreativePlan.

Status is documentation, not runtime behavior: Draft templates keep their
implementations, tests, catalog entries and sealed CreativePlans unchanged.
Redline revision 8 is the accepted engineering baseline; changing it requires a
demonstrated regression or founder feedback.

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

Revision 8 is the provisionally final candidate and accepted engineering baseline;
founder approval is pending. It replaces revision 7 after founder review rejected
face-side pocket hopping, unnatural emphasis and per-caption backing boxes. Sealed
revision 7 plans replay their approved states unchanged; the catalog no longer
selects revision 7.
The revision 8 evaluation record (windows, environment, measurements and
verdicts) is `benchmarks/evaluations/captions/redline_kinetic_rev8.json`;
reproduce it with `scripts/benchmark/evaluate_template_windows.py`.

**Typography.** Genuine bundled Helvetica Now Display ExtraBold (800) for every
word; support/key contrast comes from size and white/red color, not font
substitution, synthetic bold or stretching. Accent/hero relative scales 1.9/2.6,
hero support .90, landscape group-width cap 38%. Long support rows may regroup
into at most three measured rows before uniform shrinking, retaining at least
2:1 hero/support or 1.6:1 accent/support contrast. Every row is centered on the
block's axis (revision 7 alternated left/right rows).

**Placement.** One horizontally centered reading line: block center at 64% of
frame height in portrait and 76% in landscape, clamped inside the platform safe
area (`style/presets.py`). Portrait uses the union of TikTok, Reels and Shorts
insets unless `--preset tiktok|reels|shorts` (`PipelineConfig.platform`) names
one; landscape keeps a title-safe border. Insets are conservative approximations
of published guidance, and the wider side inset becomes the symmetric
horizontal margin for wrapping. A block moves only for a verified conflict: a
confident detector face (not an upper-person proxy) covering at least 20% of
the face box in at least 35% of its visible frames, hard occupancy, or a
medium-confidence ("strong cost") occupancy region such as a burned-in card,
evaluated with a 2.5%-of-height clearance so edge and shadow ink never touch it.
It then takes the smallest vertical shift on the same centered axis that clears
the conflict, keeps it while it stays clear, and returns after two consecutive
clear blocks. One block keeps one base position; word animation cannot move it.
No candidate passes when every position conflicts: the least-bad position is
recorded as degraded.

**Emphasis.** Focus defaults to the phrase's last eligible content word (English
end focus: "the power of AMBITION"). Quantities and contrast/negation cues
override it; topic lexicons (emotional, technical, emphasis words) only make a
word eligible. Measured acoustic stress overrides both only when an eligible
word's `acoustic_score` is at least .60 and .08 above the default ("DOUBLE 16
inch"); the combined prominence score is not acoustic evidence. Degree words and
honorifics (pretty, same, exact, Mam) never take focus. Generic labels stay
below the strong threshold. The eligible score floor is 7; strong treatments
occupy at most 35% of blocks, never adjacent blocks; hero budget and recovery
rules are unchanged. Known limit: noun-noun compounds can take end focus where
English stresses the first element ("nerve CELLS"); no part-of-speech model is
used.

**Segmentation.** The established greedy chunker runs unchanged. Redline adds
modals and clause-opening pronouns (`weak_boundary_words`) to the boundary
repair, so blocks do not end on "will", "can" or "you" when the next block
follows without a pause. After line fitting, a block that still ends on a
phrase-opening word (article, preposition, conjunction, "than", possessive) hands
it to the next block when that block still fits its rows and six-word budget
("your craving | for something you don't want"). Word objects and timestamps
never change and each word reveals at its own onset; no block is lengthened,
delayed or merged across a pause to meet a duration target.

**Readability.** A constant dark edge (4% of base size, alpha 200) sits under
the existing soft shadow; it is authored, not a safety injection, and local
readability does not strengthen it or add backing over it. Emergency backing
from extreme-brightness contrast tiers and shadow strengthening are resolved
once per caption block: a block keeps backing only when backed states cover 30%
of its display time, so support never flickers mid-caption. No Difference
blending or color inversion. Accent red colors the word only: leading/trailing
punctuation keeps the base white ("CHANGED" red, "." white). This is a grayscale evidence proxy, not a
per-glyph RGB contrast guarantee.

**Motion.** Support reveals use a 40ms opacity entrance; power words use the 90ms
eased scale settle from .96 to 1, with no overshoot, bounce or vertical motion.
Reveal follows speech onset with no perceptual delay; source word timestamps
never change.

Resolved rows, fonts, colors, support, reveal and placement are sealed through
the normal CreativePlan path. Replay consumes approved execution and never
reruns this grammar or placement. No renderer primitive is added.

Validate structural work with template tests, save/load/replay, containment and
readability checks. `scripts/diagnostics/template_smoke.py` compares exact RGBA frame
and approved-state hashes on fixed portrait/landscape speech, with optional sealed
replay encoding. This does not establish ASR or inferred-placement quality.
