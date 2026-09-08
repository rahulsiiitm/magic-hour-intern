# Audio tone evaluation (not production)

## Rendered A/B experiment (current)

`scripts/render_prosody_ab.py` runs the unmodified automatic V3 pipeline once
and intercepts its compositor call to retain the exact resolved state timeline.
That normal call produces Variant A. Variants B/C deep-copy those states and use
the same production `SubtitleRenderer`, concat timeline and final FFmpeg overlay.
Only micro-state animation durations, existing semantic-hero scale, and existing
hero-glow alpha vary. Caption bounds, word alignment, state count, layout x/y,
category, style, fonts, composition and placement are asserted unchanged in each
`evaluation.json`. Production imports no evaluation module.

- A BASELINE: untouched production `compose` output.
- B PROSODY: energy, energy contour, contextual rate, following gap, confidence,
  and smoothed signals; pitch contribution is exactly zero.
- C PROSODY + PITCH: B plus confidence-weighted pitch-rise contributions capped
  at 1.5% hero scale, 2% glow and 1.5% settle.

With `g=clip((confidence-.35)/.5,0,1)`, E=smoothed relative energy,
R=smoothed relative contextual rate, DE=smoothed energy rise, P=pitch rise,
Q=pitch confidence, O=onset and A=following-pause strength:

- B hero scale: `1 + .05*g*E`, only for an existing semantic hero.
- B hero glow: `1 + .10*g*clip(.75*E+.25*DE)`, hero only.
- B entrance duration: `1 - .09*g*clip(.65*R+.35*DE)`.
- B reveal duration: `1 - .08*g*R`.
- B settle fraction: `1 + .08*g*clip(-.6*DE+.4*A)`.
- C adds `.015*g*Q*P` to hero scale, `.02*g*Q*P` to glow, and
  `-.015*g*Q*P` to settle. Pitch never changes entrance or reveal timing.

Final safety bounds are hero `.94-1.06`, glow `.90-1.10`, entrance `.90-1.10`,
reveal `.92-1.08`, and settle `.90-1.10`. Micro-state durations are redistributed
inside each existing word interval; the interval start/end remain fixed. The
settle factor trades animation time for settled time inside that interval.

Outputs are under ignored `outputs/prosody_ab/asus` and `tom`. Each has three
full variants, labeled baseline-vs-prosody, prosody-vs-pitch, and three-way videos,
focus clips, and per-caption diagnostics. The current automatic results are
product-tech / polished-promo / tech-premium for ASUS and podcast-interview /
clean-editorial / clean-editorial for Tom.

Frame-sequence inspection confirms identical placement, line composition and
heroes. Changes are visually restrained; at normal frame sampling the three
columns are often indistinguishable. ASUS receives the clearest timing change in
the closing call-to-action around 34.57 s: entrance .964x and reveal .963x, with
no hero in that caption. Existing hero changes generally remain around 0.5-2%.
Tom is similarly subtle; the largest timing candidates are 18.14 s (slower,
entrance 1.024x) and 37.24 s (faster, entrance .972x). Calm/low-rate regions stay
near baseline. Tom's low-confidence `of one day` candidate remains nearly identity.

Pitch differences are smaller than B changes and are not clearly visible in the
sampled sequences. Largest hero pitch deltas are about -.52% ASUS and -1.03% Tom.
This does not establish perceptual value. Listening/synchronized playback remains
the acceptance evidence; static inspection cannot answer whether timing feels
better against speech. Global SSIM is .9982/.9979 for baseline-vs-B (ASUS/Tom)
and .9984/.9984 for B-vs-C, although re-encoding noise makes SSIM directional only.

Measured seconds: ASUS baseline 58.44, prosody analysis .31 plus .19 decode,
B render 20.23, C render 20.01, comparisons 25.63 total; Tom baseline 63.20,
prosody analysis .32 plus .21 decode, B render 41.21, C render 41.46,
comparisons 44.45 total. Focus extraction adds under .5 seconds per video.
Repeated rendering dominates; acoustic analysis remains under one second.

The first rendered ablation should keep only entrance modulation at +/-8%.
The current diagnostics already expose entrance, hero/glow, reveal and settle
factors separately, so clips can be selected without full extra renders. Static
inspection suggests entrance/reveal timing is the only change large enough to
evaluate readily; hero/glow is too subtle in many segments, settle is hard to
separate, and pitch adds no obvious visual benefit. Human playback review should
decide whether B feels more synchronized. If B is imperceptible, raise only the
entrance cap to the already tested +/-10% bound; do not amplify every channel.

## Continuous prosody iteration (current)

The current entrypoint is `python -m scripts.evaluate_prosody VIDEO --metadata
SAVED.json --output outputs/prosody/NAME.json --make-review-clips`. It uses
`scripts/prosody_signal.py`; the earlier label experiment below is retained for
comparison. Continuous motion previews never read tone labels. Neither entrypoint
is called by production. Only ASUS and Tom Holland were evaluated.

Outputs: `outputs/prosody/asus.html` and `tom.html` provide chronological tables
and embedded listening clips. JSON retains per-frame contours, raw segment
measurements, contributions, baselines and previews. CSV/Markdown contain the
full chronological timeline (29 ASUS, 31 Tom intervals). Five high regions, five
low regions and three rises/falls are selected independently, then deduplicated:
12 ASUS clips and 15 Tom clips. Transition clips include the preceding caption.
All 27 clips decoded successfully and contain audio/video streams.

### Definitions and methods

`ProsodyProfile`: relative_energy, relative_pitch (nullable), energy_rise,
pitch_rise, pitch_slope (semitones/s, nullable), pitch_variation (robust semitone
spread, nullable), speaking_rate, relative_rate, rate_change, onset_strength,
pause_strength, confidence and pitch_confidence. No emotional valence is inferred.

Relative signed measurements use `(value - median)/(3 * robust_scale)`, clipped
to [-1,1]. The robust scale is 1.4826*MAD with existing floors: 3 dB energy,
1.8 semitones pitch, .75 words/s rate. These floors prevent division by tiny
within-video variation; they are experimental numerical safeguards, not emotion
thresholds. Baselines use frames in caption spans; pitch additionally requires
periodicity and sufficient energy. Raw Hertz/dBFS are diagnostic only.

Energy uses 40 ms RMS frames at 20 ms hops. Begin/end are median endpoint thirds;
the whole segment retains mean, median, peak, peak time, rise and robust slope.
Slope is the median of pairwise slopes over at most 12 temporal median bins.
Onset compares beginning energy with the preceding 200 ms. This envelope can
contain phoneme, music or edit effects as well as speaker delivery.

Pitch uses the existing autocorrelation estimator. Contours are measured in
semitones, with begin/end also exported in Hz. At least five valid frames and
20% coverage are required. Pitch confidence is coverage/.6 (bounded at one),
attenuated by the fraction of adjacent voiced-frame jumps exceeding six
semitones. Such jumps are not automatically octave-corrected. Missing pitch has
zero contribution; long missing spans and systematic octave errors remain risks.

Contextual word-midpoint rate uses the existing centered 2.5 s window. Local rate
is retained. Rate change is the difference from the preceding contextual rate,
normalized by the video rate spread; acceleration divides by caption-center time
difference. Before/after gaps come from caption bounds and are proxies, not VAD
silence. Unknown edge gaps are zero. Pause strength is gap/(gap+1.25 seconds).

### Intensity and continuity

Let E, R, DE and DP denote bounded relative energy, relative rate, energy rise
and pitch rise; Q is pitch confidence and O is positive onset strength:

`raw_intensity = clip(.5 + .22*E + .14*R + .08*DE + .04*Q*DP + .02*O, 0, 1)`

Every contribution is exported. Unusable segments return .5 with confidence 0.
The scalar is a summary only; previews use the separate continuous components.
Evidence confidence retains duration, word count, contextual coverage and energy
support, with a .7+.3*Q pitch factor. Confidence is not calibrated accuracy.

Smoothing retains 75% of each raw value and combines 25% confidence-weighted
immediate neighbors within two seconds. It does not bridge gaps >= .5 seconds.
Raw and smoothed intensity, energy, rate and rises are retained. This is offline
lookahead, not a streaming implementation. Contours keep actual sample times;
segment summaries do not invent interpolation through silent gaps.

### Continuous CaptionMotionPreview

The base consists of unit multipliers of inherited style, not fabricated font
or actual renderer values. Existing semantic hero identity is copied verbatim
when available; otherwise null. The analyzer never selects a hero.

With `g=clip((confidence-.35)/.5,0,1)` and smoothed E/R/DE/DP:

- Hero scale: `1 + .05*g*E`, plus at most `+.015*g*Q*DP` with pitch.
- Glow: `1 + .10*g*clip(.75*E+.25*DE)`, plus at most `+.02*g*Q*DP`.
- Entrance duration: `1 - .09*g*clip(.65*R+.35*DE)`.
- Reveal duration: `1 - .08*g*R`.
- Settle fraction: `1 + .08*g*clip(-.6*DE+.4*pause_after_strength)`,
  plus `-.015*g*Q*DP` with pitch.

These affect only hypothetical behavior fractions. No placement/upward movement,
font, category, text, alignment or chunk changes are represented. Settle fractions
do not extend caption intervals. Baseline or low-confidence input returns identity.

### Measurements

| Stage (seconds) | ASUS | Tom |
|---|---:|---:|
| Audio decode | .0713 | .1030 |
| Offset probe | .0055 | .0145 |
| Saved timestamps | .0019 | .0016 |
| Energy frames | .0093 | .0104 |
| Pitch extraction | .2252 | .2228 |
| Speaking rate | .00023 | .00029 |
| Contour resolution | .0365 | .0395 |
| Smoothing | .00032 | .00033 |
| Preview generation | .00107 | .00119 |

Stage times exclude imports and artifact encoding. Both runs reuse saved word
timestamps; ASUS originally used small.en ASR/chunker while Tom used saved V3
aligned intervals. Acquisition is identical during this evaluation, but original
alignment/grouping provenance still differs; cross-video accuracy is not controlled.

ASUS combined peaks: 33.64 (.626), 34.26 (.604), 35.26 (.596), 30.96 (.578),
7.04 (.564). The highest rate is 6.0 words/s at 34.26; slowest 1.6 at 12.28.
The largest relative energy median is the short `else.` at 26.14 (+.297) with
only .17 confidence. Strong pitch rise: 35.26 (+.729); fall: 18.58 (-.860).

Tom combined peaks: 34.86 (.599), 36.34 (.583), 31.36 (.572), 32.16 (.570),
33.50 (.565). Highest rate 5.2 at 27.10; slowest .8 at 10.92. Strongest relative
energy median is `my work to bed` at 36.34 (+.185). Strong pitch rise at 38.12
(+.604); fall at 1.98 (-.850). These extrema are detector candidates, not listening
validation. In particular, `of one day` remains a combined contour peak even
though contextual rate is only 4.4 words/s: its .36 confidence reduces motion
almost to identity. This is a remaining short-fragment artifact worth reviewing.

Total adjacent intensity variation drops 1.545 -> .990 (ASUS) and 1.734 -> 1.125
(Tom). Highest peaks retain .626/.642 and .599/.619 respectively. This demonstrates
numerical stability and preservation of detected peaks, not preservation of human
perceived emphasis. ASUS peaks cluster near the closing call to action; Tom's
peaks cluster in the later family discussion. Both need human listening review.

Example ASUS 33.64 preview: hero 1.0042x, glow 1.0171x, entrance .9689x,
reveal .9815x, settle .9712x. Tom 34.86: hero 1.0002x, glow 1.0007x,
entrance .9993x, reveal .9995x, settle .9995x. Semantic hero is null in these two
examples because no hero was supplied; the tests also verify identity preservation
for a supplied hero.

### Recommendation and checks

Continuous signals are a better fit for bounded motion than hard tone labels.
Keep energy contour, contextual rate, confidence, and gap-aware smoothing for
an evaluation-only A/B. First compare entrance-duration modulation only, capped
at +/-8%, preserving speech alignment and all other style fields. Review these
clips before interpreting the A/B as evidence of improvement. Pitch contour
should remain an ablation; do not promote its incremental value without listening
agreement. Drop local rate as a controller, categorical preset switching and
emotional inference. Keep pitch variation, acceleration and gap metrics diagnostic
until their utility is established. No neural model is needed for this step.

11 new continuous-signal tests passed; full suite: 528 passed. Synthetic tests
cover gain normalization, pitch normalization and rises/falls, energy rises/falls,
missing pitch, rhythm/gaps, smoothing/peak retention, bounds, baseline identity,
semantic identity and absence of production imports. Production files unchanged.

This experiment is isolated in `scripts/` and tests. It does not change or feed
the renderer, style profiles, caption timing, chunking, category, fusion, hero
selection, font, placement, or animation configuration. `valence` is always null.

## Architecture

`video -> existing 16 kHz decoder -> frame features`

`saved captions + word timestamps -> segment aggregation -> recording-relative normalization -> raw arousal -> temporal smoothing/hysteresis -> ToneProfile -> review artifacts`

One full decode is performed. The existing first-frame probe supplies the media
time offset. ASUS timestamps were acquired once with the existing cached
`small.en` ASR, transcript normalizer and chunker, then saved in
`outputs/audio_tone/asus_timestamp_source.json`. Both controlled runs load saved
captions and word timestamps; ASR time is excluded from tone-analysis time.

## Features and ToneProfile

Forty millisecond frames at a 20 ms hop provide RMS energy and normalized
autocorrelation pitch (70-400 Hz, periodicity >= .70). Per-caption exports include
linear RMS and dBFS, peaks, pitch mean/std/variation and coverage, local and
contextual speaking rate, pause-energy proxy, preceding caption gap, intensity
change, raw/smoothed arousal, confidence, label, ablations and preview style.

`ToneProfile` contains:

- `arousal`, `raw_arousal`, `intensity` in [0,1]
- `local_speaking_rate`, `contextual_speaking_rate` in words/second
- `pitch_mean` in Hz or null; `pitch_variation` in semitones or null
- `energy` as linear RMS
- `label`: CALM, NEUTRAL, ENERGETIC or INTENSE
- `confidence`: evidence support, not calibrated correctness
- `valence=None`

## Contextual rate and confidence

Local rate remains `caption words / caption duration`. Contextual rate counts
actual word midpoints inside a centered 2.5 second window. The window is clipped
to decoded media bounds, and its actual span is the denominator. Saved metadata
without words gets uniformly spaced word-midpoint approximations and declares
that limitation. The recording baseline is median/MAD contextual rate.

This changes Tom's `of one day` fragment from 8.82 local words/s to 4.40
contextual words/s. It is now NEUTRAL at .60 smoothed arousal and .36 confidence,
instead of being promoted by its 340 ms chunk boundary.

Confidence is deliberately multiplicative:

`0.85 * duration_support * word_support * context_coverage * context_word_support * energy_support * (0.70 + 0.30*pitch_support)`

Duration reaches full support at .8 s, word support at three caption words,
context support at five words over the full 2.5 s window, and pitch support at
50% periodic-frame coverage. Silence, no words, <.3 s, <90% waveform coverage,
or too few frames abstain at confidence zero. Future preview modulation is gated
below .35.

## Scoring and temporal stabilization

Robust baselines use median and 1.4826*MAD, with scale floors of 3 dB, .75
words/s and .15 log2-Hz. Relative z scores are clipped to [-3,3].

- energy-only: `.5 + .14*energy_z`
- energy + context: `.5 + .14*energy_z + .10*context_rate_z`
- main: `.5 + .14*energy_z + .10*context_rate_z + .04*pitch_mean_z`
- intensity: `.5 + .18*energy_z`

Raw arousal retains 65% weight and receives 35% from confidence-weighted caption
neighbors within two seconds, decaying linearly with distance. A narrow hysteresis
band enters ENERGETIC at .64 and releases below .60; CALM enters at .36 and
releases above .40. This retains genuine high-contrast changes while avoiding
threshold chatter. Raw and smoothed values and labels remain available.

## Controlled benchmark results

| Measurement | ASUS | Tom Holland |
|---|---:|---:|
| Saved segments | 29 | 31 |
| Final CALM / NEUTRAL / ENERGETIC / INTENSE | 0 / 21 / 8 / 0 | 0 / 30 / 1 / 0 |
| Raw CALM / NEUTRAL / ENERGETIC / INTENSE | 2 / 17 / 10 / 0 | 2 / 25 / 4 / 0 |
| Contextual rate baseline | 3.60 words/s | 3.60 words/s |
| Confidence median / minimum | .82 / .16 | .85 / .15 |
| Audio decode | .074 s | .103 s |
| Audio offset probe | .006 s | .014 s |
| Timestamp acquisition from saved JSON | .002 s | .002 s |
| Feature extraction | .249 s | .268 s |
| Normalization and tone resolution | .014 s | .022 s |
| Tone analysis total | .264 s | .290 s |

These CPU measurements exclude ASR and artifact/clip writing. The one-time ASUS
timestamp acquisition took 10.84 seconds. No dependency was added.

## Feature ablation

| Variant | ASUS rank correlation / label changes / flips | Tom rank correlation / label changes / flips |
|---|---:|---:|
| Energy only | .770 / 11 / 5 | .502 / 6 / 0 |
| Energy + contextual rate | .955 / 2 / 9 | .937 / 3 / 8 |
| Energy + contextual rate + pitch mean | 1.000 / 0 / 9 | 1.000 / 0 / 10 |
| Exploratory pitch variation | .930 / 4 / 13 | .948 / 2 / 8 |
| Exploratory pause ratio | .952 / 3 / 13 | .840 / 8 / 11 |

Contextual rate contributes substantial within-video ranking separation. Pitch
mean makes only two ASUS and three Tom label changes versus energy+rate; listening
review is needed to establish whether those changes are better. Pitch variation
increased ASUS instability, while pause ratio was unstable on both, so neither is
used in the main score. Temporal smoothing plus confidence gating reduced adjacent
label flips from 9 to 4 on ASUS and 10 to 2 on Tom.

## Human review artifacts

Each benchmark has 11 selected segments spanning arousal extremes, near-neutral,
low-confidence and shortest-fragment cases. The Markdown/CSV rows contain all
requested measurements, explanations, base style, proposed factors and resolved
hypothetical values. Short MP4 clips include 350 ms context on each side.

- `outputs/audio_tone/asus_controlled_review.md` and `.csv`
- `outputs/audio_tone/asus_controlled_review_clips/`
- `outputs/audio_tone/tom_controlled_review.md` and `.csv`
- `outputs/audio_tone/tom_controlled_review_clips/`
- matching `_review_clips.ps1` scripts reproduce clips with the configured FFmpeg

Promising metric examples include ASUS `It's a little on` (local 7.14,
contextual 4.40, arousal .71, ENERGETIC, confidence .59) and the quieter ASUS
`GPU.` (arousal .36) correctly gated to NEUTRAL at confidence .16. Tom `I'd say
sort of` is the only stabilized ENERGETIC interval (.64, confidence .64).

These are candidates for listening, not claimed perceptual successes. Potential
failures remain: chunk-relative word allocation, music/noise, edits, compression,
multiple speakers, pitch octave errors, and a short fragment that may inherit a
neighboring delivery rate. No human labels exist yet.

## Evaluation-only ToneModulationPreview

The preview keeps font and placement immutable and never reaches production.
Changes are interpolated from zero at confidence .35 to full at .80 and bounded.

| Label | Entrance | Hero scale | Glow | Emphasis |
|---|---:|---:|---:|---:|
| CALM | 1.12x | .97x | .90x | .95x |
| NEUTRAL/uncertain | unchanged | unchanged | unchanged | unchanged |
| ENERGETIC | .92x | 1.04x | 1.08x | 1.06x |
| INTENSE | .85x | 1.07x | 1.15x | 1.12x |

Hard bounds are 170-230 ms entrance, .95-1.08 hero scale, .85-1.20 glow and
.90-1.15 emphasis. The ASUS example above previews 191.3 ms entrance, 1.022 hero
scale, 1.044 glow and 1.033 emphasis. Neutral and low-confidence examples exactly
equal the base style. Fonts, placement, text, timings, chunks, category and preset
identity cannot be changed by this structure.

## Reproduce

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate_audio_tone "C:\Users\Rahul\Downloads\vidssave.com The Coolest Looking Gaming Laptop! ASUS Zephyrus Duo #laptop #asus 720P.mp4" --metadata outputs/audio_tone/asus_timestamp_source.json --output outputs/audio_tone/asus_controlled.json --make-review-clips

.\.venv\Scripts\python.exe -m scripts.evaluate_audio_tone benchmarks/inputs/tom_holland_social_anxiety_01.mp4 --metadata benchmarks/metadata/tom_holland_social_anxiety_01_style_v3.json --output outputs/audio_tone/tom_controlled.json --make-review-clips
```

## Decision

The features provide plausible relative ranking candidates cheaply, and contextual
rate fixes the clearest short-caption artifact. They are not yet validated against
perceived delivery. Pitch has small, mixed incremental impact; smoothing clearly
reduces label chatter; gating is conservative and catches the most obvious weak
segments. Proceed next to human labeling of these clips, then an evaluation-only
rendered A/B only if agreement is acceptable. Do not integrate production or add
a learned speech-emotion model before that evidence exists.
