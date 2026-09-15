# Creative reference understanding: evaluation checkpoint

## Scope and architecture

Only the two supplied reference videos were inspected. Original files are read
directly and remain untouched. No edited video, source separation, neural emotion
model, OCR model, VLM dependency or production configuration is introduced.

`CreativeEditingAnalyzer` produces measured shot/audio candidates, reuses cached
ASR/normalization/prosody, and merges explicitly sourced visual-review observations.
It is a measurement-plus-review harness, not an autonomous creative-understanding
model. Subject/type recognition and creative intent are unknown without review.
Video-specific observations live in ignored output JSON, not executable rules.

Reusable components inspected:

- `speech.transcription._load_model`: cached local small.en Whisper; `obtain_timestamps`
  feeds a decoded audio array to it, avoiding a second audio decode.
- `normalize_transcript_words`, existing chunker, `analyze_captions`: normalizer,
  candidate semantic heroes and approximate speech windows are reused unchanged.
- `speech.alignment`: available but not used because its file API decodes audio
  again; this run exports ASR word timestamps, explicitly not forced alignment.
- `ContentCategory`, `StyleSelector`, `StyleProfile`: future identity input;
  not invoked to impose a subtitle style on a reference edit.
- `prosody_signal.analyze_prosody`: reused as mixed-track acoustic evidence;
  isolated voice energy is left null because music contaminates the signal.
- `visual_genre.OpenCVFrameDecoder` and contact sheets: existing five-frame
  sampler is too sparse for shot timing. A dedicated 5-fps evaluation pass uses
  OpenCV histogram/pixel changes and Pillow review sheets.
- FFmpeg video metadata and audio time offset; existing benchmark conventions
  for ignored output directories and structured reports.
- `VisionAnalyzer` has subject/foreground/saliency analysis that could later
  inform placement; it cannot establish why a reference editor chose a shot.

## Representation and measurement limits

CreativeSegment carries start/end/duration, ASR transcript status, semantic
function/importance/hero candidate, shot type/subject/framing/motion, mixed audio
energy, audio onset associations, separate semantic and prosody associations,
observed text, typography role/details/placement, action, observation,
interpretation, confidence and evidence source. Unknowns remain null/unknown.
Confidence on reviewed rows is a subjective review confidence, not calibrated
model probability. Semantic importance remains null rather than fabricating scores.

Cut candidates require histogram distance >.48 plus mean pixel change >.10,
sampled near 5 fps; candidates closer than .45 s are suppressed. Camera reframing,
monochrome cuts, subtle dissolves and fast edits can be missed. Candidate timing
has roughly .2-s precision, not frame accuracy. Frames are decoded sequentially
once per visual pass and sampled in memory. Annotated creative boundaries may
subdivide detected shots (e.g. Friends return at ~44.2 s and end card at ~58 s).

Audio candidates are positive spectral flux maxima above median + 3 MAD, with
.2-s suppression. Event association tolerance is .18 s. These are mixed audio
accents, not music beats, downbeats, drops or phrase boundaries. Speech onset and
music onset cannot be distinguished without additional evidence. Relative prosody
is not interpreted as emotional valence. Musical phrase boundaries stay unknown.

Typography is model visual review of sampled frames, not OCR tracking. Observed
text strings are readable examples in a reviewed interval, not exhaustive exact
onset/exit text events. Script/serif/sans roles are descriptive; exact font names,
glow settings and entrance/exit mechanics remain unverified.

## Travel grammar

16.32 s; 9 detected shots. Shot durations: 3.60, 1.80, 1.60, 1.40,
1.60, 1.60, 1.40, 1.20, 2.12 seconds.

- Identity: scenic motorcycle journey; weather, water and mountain variation.
- Semantics: landscape scale and rider viewpoint communicate journey visually.
  English ASR's "Thank you so much for watching!" is suspicious and excluded
  from semantic interpretation; soundtrack language/lyrics remain unverified.
- Rhythm: long opening, faster middle, somewhat longer final hold. Music-driven
  causation is not established.
- Visual decisions: recurring rider/road anchors connect disparate landscapes.
- Typography: yellow handwritten/script accents plus small white companions;
  often to the side of rider/waterfall. This is a lyrical graphic hierarchy,
  not evidence of named location titles. Exact script wording is often unreadable
  in sampled frames. Do not label it sparse throughout: text recurs after opening.
- Restraint: sampled first ~3.6 s has no readable text; the environment is the
  primary image and later text generally occupies a small part of it.

The emotional interpretation of awe/freedom is plausible from figure-to-landscape
scale, not a detected emotion or verified editor intention.

## Friends grammar

59.02 s; 19 automatic shot candidates, expanded to 21 creative intervals through
review. The detector misses some same-background camera changes and later returns.

- Identity: dark speaker footage alternating with illustrative film/TV scenes.
- Semantics: claim -> examples of commonality -> shared reaction -> isolation
  -> being understood -> conclusion. Speaker text and B-roll correspond closely.
- Rhythm: short montage shots (~.83–1.46 s) contrast with speaker spans of
  ~7.51 and 10.22 s; these spans can contain camera-angle changes not detected.
- Visual decisions: return to the same speaker framing anchors the argument.
- Typography: white sans captions dominate, with script words (close/closest,
  disappears, logic), larger serif concept text (Eye sharing), and uppercase
  phrases around the emotional payoff. Exact fonts are not identified.
- Restraint: extended speaker passages explain and conclude instead of inserting
  unrelated illustrative footage. This is observed holding, not proof of an
  intentional decision to avoid all motion. Text remains fairly dense.

Strongest semantic match: meeting-room B-roll on "happens in the room", then
faces/interactions while describing eyes finding someone with the same reaction.
The phrase "inside your own head" accompanies a solitary close-up. The later
"YOU FEEL UNDERSTOOD" is paired with intimate imagery. These establish association;
whether the imagery creates the desired emotion requires viewer judgment.

## Audio association sanity check

Travel: 34 onset candidates; 3/8 cuts within .18 s. A single +.5-s circular-shift
control gives 8/8. Friends: 120 candidates; 16/18 near cuts, shift control 13/18.
The high accidental match rate and mixed speech/music prevent a causal music claim.
The single shifted control is a warning, not a statistical significance test.

## Comparison and transferable principles

| Dimension | Travel | Friends |
|---|---|---|
| Primary observed organization | Landscape sequence | Spoken argument plus illustrations |
| Speech evidence | English ASR unreliable | Coherent ASR, supported by visible captions |
| Music evidence | Onset candidates only | Onset candidates contaminated by speech |
| B-roll function | Main scenic visual narrative; no established A-roll | Illustrates narrated concepts |
| Type | Yellow script/white companion hierarchy | Sans captions with serif/script emphasis |
| Pace | Slow opening, brisk scenic middle | Montage bursts alternating with longer speaker spans |
| Possible emotional strategy | Scale, journey, sensory variety | Recognition, shared experience, connection |
| Restraint | Opening scenery without readable text | Staying with speaker through explanation/conclusion |

Evidence-backed reusable relationships: maintain a recurring visual anchor;
use hierarchy to distinguish a central phrase; contrast holds and montage bursts;
place text away from the main scenic feature where space permits; select imagery
that corresponds to a concrete narrated concept. Weak hypotheses: face holds
preserve emotional connection; script conveys intimacy; music drives the travel
cut sequence. No hardcoded genre-to-edit rules are added.

## Future planner contract (proposal only)

```python
CreativeContext(
    identity_constraints, category, transcript, semantic_beats,
    prosody, music_events, visual_segments, saliency, evidence_provenance
)
CreativePlan(segments=[CreativeDecision(
    start, end, visual_action, typography_role, motion_profile, placement,
    broll_intent, transition, observation_ids, rationale, confidence,
    alternatives, preserve_alignment=True
)])
```

Planner owns creative choices; renderer executes resolved instructions.
Missing capabilities: reliable multilingual speech/lyric discrimination, text
tracking/OCR, frame-accurate cut/transition detection, separated music evidence,
semantic visual correspondence, and human validation of causal explanations.
Next experiment: review/refine boundaries and text events on these same references,
then score evidence-grounded semantic-to-shot associations against reviewed labels.
Do not start rendering generation or B-roll retrieval yet.

## Outputs and verification

`outputs/creative_editing/{travel,friends}/` each contains timeline.json,
timeline.csv, report.md, review.html, contact_sheet.jpg, representative shot frames,
review_annotations.json and acoustic_cache.json. Review HTML links to the untouched
original video with seek buttons; local browser file-access policy may require
opening the original directly. Playback is not automatically stopped at segment end.

Cold analysis: Travel 15.62 s, Friends 19.38 s (concurrent runs).
Cached reviewed rerun: approximately 1.6 / 4.5 s. No ASR/audio decode repeated on
cached reruns. No generated assets are tracked.

Tests cover serialization, valid intervals/order/overlaps, shot suppression,
audio/semantic association, text-role validation and production import isolation.
Full suite: 545 tests passed. Production files unchanged; no commit/push.
