# Short podcast reference policy

This area owns the analysis of the two supplied edited reference videos and the
V3 short-form typography policy. It does not own the general creative experiments
or long-form speaker-adjacent geometry.

## Reference evidence

| Reference | Decoded metadata | Observed treatment |
| --- | --- | --- |
| Dr. Sahar Yousef | 1280 x 720, 30 fps, 592 frames, 19.733 s | Large white sans phrases, occasional calligraphic words, selective yellow emphasis, center or composition-specific placement |
| Tom Holland | 1268 x 718, 30 fps, 747 frames, 24.900 s | Compact white bold sans phrases in negative space, progressive word accumulation, much heavier isolated uppercase emphasis |

These are observations from sampled frames, including 0.2-second checks around
selected reveals, not extracted font metadata or a recovered editing project.
Exact typefaces cannot be established from raster frames. Inter Bold,
Montserrat ExtraBold, and Allura are bundled approximations chosen for similar
roles; they are not claims about the original fonts.

### Sahar: how the edit works

- At 2.2 s, `WHO` occupies the center; by 2.4 s, the smaller script `am` appears
  below it. Weight, case, and contrasting letterform separate statement from
  connective speech without coloring every word.
- At 3.8-4.1 s, small white `what's` sits above large yellow `POSSIBLE`.
  The selective color and size make the key concept the first reading target.
- Around 5.6 s, a script phrase overlays the speaker's torso. At 8.8-9.1 s,
  script `because` sits alongside sans `nothing`. The accent provides editorial
  variety, while the surrounding sans text maintains quick readability.
- Around 10.5 s, `IS REAL` returns to heavier uppercase sans. Around 14 s,
  `We can make` is simpler and smaller. The edit varies emphasis rather than
  keeping every phrase equally loud.
- The early inset/zoom, film inserts, darkened footage, and ending brand card
  are picture editing and branding. They are not subtitle placement rules.

### Tom: how the edit works

- At 0.4-0.8 s, `only a` then `fool` accumulate in a reserved block to the
  speaker's right. Previously revealed words stay in place, reducing rereading.
- At 4.8-5.2 s, isolated `YOU` then `CRACK` use a much heavier uppercase face
  near the horizontal center, below the table. The empty dark area supplies
  contrast without a large outline or glowing sticker effect.
- At 15.0-16.0 s, `where you / can rest and / recoup` builds as a small multiline
  block. The source occasionally uses wide word spacing; this is not copied as
  arbitrary justification because it can break on other text and aspect ratios.
- Later close-ups put some text near head height. The reference is not uniformly
  face-safe; those positions are not authorized production upper anchors.

## Production routing

Short clips use the standard production analysis, planning, compiler and layout
path. The automatic short-editorial override and its dedicated centered renderer
route have been removed. Standard scene-cut evidence feeds silent-tail trimming.
The preset definitions and reference tooling below remain available for explicit
configuration compatibility and reference evaluation; they do not select a
special production route.

## Historical reference implementation: Shamani-first short clips

### Placement and composition

Short editorial uses a fixed center anchor at 50% frame height. It intentionally
does not use the long-form person/free-space planner. Every phrase is measured
in full before its first reveal; base X/Y stays fixed across all its words.
A manual position still wins; top/upper requests still resolve to bottom-safe.

The deterministic short-form treatment planner chooses:

- **Impact:** bold uppercase key concept, selective muted yellow `#EADC52`,
  with supporting words above when the emphasis ends the phrase.
- **Statement:** a short impact phrase stays in one uppercase white block.
- **Script:** cream cursive emphasis with a bold supporting line. Initial
  connective/reflective cues get their own centered line so flourishes cannot
  crowd the following word.
- **Quiet:** a phrase without a meaningful emphasis candidate stays simple.

Selection uses existing semantic hero analysis plus a small, explicit set of
impact and reflective/connecting cues. It is deterministic, not random font
rotation. Original token order and timing are preserved. This is a rule-based
editorial system, not human-level interpretation of every possible sentence.

The body is Manrope ExtraBold. The base size is 1.50 times the resolved V3 size;
impact emphasis targets 1.65 times body size and script 1.95. Font-pair optical
scales carry those ratios through both layout and renderer resolution. Complete
phrases shrink as a unit if needed to fit two lines and the frame. Local reveals
use opacity and restrained scale, with zero translation. The normal shadow and
no-glow treatment preserve readability without a heavy sticker outline.

### Script choices

| Preset | Cursive face | Character |
| --- | --- | --- |
| `podcast-short-editorial` | Italianno | Flowing, restrained calligraphic default |
| `podcast-short-calligraphy` | Great Vibes | More ornate capitals and connected strokes |
| `podcast-short-signature` | Parisienne | A lighter handwritten signature character |

These are actual bundled font binaries with individual OFL files, not synthetic
italic transforms. Sources are recorded in `assets/fonts/SOURCES.md`.
No runtime download is required. The font choice stays consistent across a clip;
impact moments use the matching bold body family. None of these treatments uses
Poppins or Rajdhani.

Use the existing CLI option, for example:

```powershell
.venv/Scripts/python.exe -m src --help
# Select through the existing caption-style-preset option:
# --caption-style-preset podcast-short-calligraphy
```

Category/format gating remains V3 podcast/talking-head only. Exactly 60 seconds
still belongs to short form; 60.01 seconds belongs to long form. Explicit format
and unrelated manual preset overrides retain precedence. Long-form geometry,
other categories, and V1/V2 behavior remain outside this policy.

### Ownership

- `src/podcast_short_form.py`: treatment and centered placement.
- `src/caption_style_presets.py`: registered font choices.
- `src/pipeline.py`: short-format integration.
- `SubtitleState.visual_style`: exact per-caption style passed to the compositor.
- `SubtitleRenderer`: bounded cache dispatches to the same rendering implementation.
- `scripts/podcast_short_form/showcase.py`: calls the production treatment function,
  LayoutEngine, and compositor; no alternate subtitle drawing implementation.
- `outputs/podcast_short_form_reference/shamani/`: current previews and diagnostics.
  Earlier Sahar/Tom probe folders are historical analysis artifacts.

The showcase has illustrative timing on neutral plates because the supplied
videos contain burned-in captions. It does not remove those captions or claim
to be a speech-aligned final re-edit. Run it with:

```powershell
.venv/Scripts/python.exe -m scripts.podcast_short_form.showcase
.venv/Scripts/python.exe -m pytest tests -q -p no:cacheprovider --basetemp outputs/podcast_short_form_reference/test-run
```

The generated `shamani/index.html` contains three motion previews and contact
sheets. `verification.json` records actual composition, font, fixed coordinates,
uncropped visual bounds, video dimensions/fps/frame count, and decoding checks.
Tests cover centered default routing, manual upper fallback, per-word fixed
coordinates, word-onset constraints, portrait/landscape bounds for all three
fonts, two-line limits, and per-caption renderer equivalence.

### Limits

Centered captions can overlap a torso or other image content; this is the
explicit short-form editorial direction, not a face-safe placement guarantee.
The policy does not insert film footage, zoom the picture, copy branding, or
infer the exact original typeface from pixels. There is no claim of full
speech-aligned acceptance on the supplied edited references.
