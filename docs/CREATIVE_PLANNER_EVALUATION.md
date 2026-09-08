# Independent creative planner evaluation

## Boundary and provenance

The planner consumes CreativeContext only. The evaluator loads cached analyzer
JSON, projects an allowlist, generates decisions, and only then compares against
reference fields. No new audio decode, ASR, model download, rendering or retrieval.
No file-name/video-specific rule is present.

Included: ASR words/confidence, freshly grouped semantic beats, existing semantic
hero candidates, relative acoustic evidence, uncertain soundtrack accents, and
an unordered deduplicated visual-subject inventory. The inventory preserves only
face/scenic/other content kinds, not reference B-roll labels. Category is
unspecified here; it is a future identity constraint, not a fabricated prediction.

Excluded: reference action, typography, placement, creative reason, observed text,
semantic judgments, cut times, shot start/end/order and reference confidence.
Speech-quality rejection is allowed content validation: Travel's suspicious
English ASR is excluded. It is not proof the track contains no vocals.

This is a restricted retrospective evaluation, not a raw-footage experiment:
the human already selected the source images and edited soundtrack, and the
subject inventory comes from reviewed frames. This residual selection bias
cannot be eliminated with only final reference videos. Future tests need raw
assets. The reference grammar informed broad hypotheses, but no thresholds were
optimized against these two outcomes.

## Context and decisions

CreativeContext: duration, category, semantic_beats, prosody_timeline,
music_timeline, available_shots, provenance. Semantic beats end at sentence
punctuation or the first word crossing a 3-second window; they do not use reference
cuts. Existing hero selection supplies candidates but the current motion policy
operates at beat level, not per hero. Importance is an explicit lexical heuristic,
not a learned semantic score: .8 for a question/reflection, otherwise .5.

CreativeDecision: interval, transcript, visual_action, typography_role,
continuous motion_profile, placement_intent, B-roll concept/confidence/reason,
transition_intent, emphasis_strength, pacing_intent, confidence, reasons,
scores and score_components. No exact font, asset ID, render preset or pixel layout.
Visual/action vocabulary remains small; no-text is a typography decision.
BrollIntent should_use describes a new cut request, not ongoing B-roll occupancy.

## Scoring (fixed hypotheses)

All support values are [0,1]. V = visualizability (.8 for recognized concept,
.2 otherwise); N = concept changed from previous beat; S = min(time since last
visual change / 6,1); M = confidence * strength of verified music near boundary;
F = emotional-face relevance (.85 reflection, .15 otherwise, zero without face);
U = 1 - confidence.

```
cut_to_broll = .4V + .2N + .2S + .1M - .35F - .25U
stay         = .3 + .4F + .2U
scenic_change = .5S + .2M - .2U
```

Cut requires confidence >=.5, recognized concept, cut score > stay score, and
>=3 seconds since previous visual change. Otherwise return/stay on primary.
Scenic changes require score >.25; scenic holds use an independent 3-second
proposal grid. Reliable music within .3 s can shift that grid; it cannot force
every onset into a cut. No trusted music exists in these two cached analyses.
All mixed onsets receive .2 confidence, below the .7 music admission threshold.

Decision confidence = min(mean ASR confidence, visual inventory confidence),
or .75 * visual confidence without trusted dialogue. Reviewed visual inventory
confidence is conservatively fixed at .75; this is not calibrated confidence.

Reflection words include fear/alone/love/understood, etc. Concept cues map to
generic descriptions: people sharing activity, exchanging a reaction, solitary
person, shared room, traveler in landscape, computer use or celebration.
This small lexicon misses paraphrase and causal meaning; it does not retrieve clips.

Motion uses confidence-weighted overlap means of relative energy E, rise D and
rate R. Emphasis = clip(importance * confidence * (.5+.3max(E,0)+.2max(D,0))).
Entrance = clip(.2confidence+.3max(D,0)); pacing = clip(.5+.2R);
settle = clip(.2confidence+.2max(-D,0)). Low-confidence emphasis/entrance are zero.
These are intents, not rendered timing changes. Music-contaminated acoustic
confidence remains inherited and is a limitation, not isolated voice evidence.

Typography: no trusted words -> NO_TEXT. Otherwise CLEAN_CAPTION; importance
>=.75 with adequate confidence -> EDITORIAL_SERIF for reflection or DISPLAY_HERO
for questions. No inferred location names or handwritten travel titles.

## Results

| Metric | Travel | Friends |
|---|---:|---:|
| Planned visual change events | 2 | 9 |
| Observed automatic cut candidates | 8 | 18 |
| One-to-one matches within .5 s | 1 | 5 |
| Event precision | 50.0% | 55.6% |
| Event recall | 12.5% | 27.8% |
| Duration-weighted action-family agreement | 22.1% | 40.9% |
| Exact typography-role agreement | 22.1% | 68.1% |
| Binary restraint agreement | 58.8% | 82.0% |
| Binary B-roll-request agreement | 100% | 56.5% |
| Semantic-window coverage | N/A | 100% |
| Trusted music alignment | N/A | N/A |

These measure structural similarity only. Travel's 100% B-roll score is all
negative agreement, not a success at choosing B-roll. Restraint also counts
agreement that neither chose restraint. Semantic coverage is mechanical inclusion,
not comprehension. Reference action/typography labels are coarse span labels;
not every within-span text/camera event was annotated. Intent families merge
scenic and illustrative departures, while role agreement stays exact rather
than inventing subjective partial credit. Timestamp matches may be coincidental.

Travel produces six intervals, no text, and scenic cut requests at 6 and 12 s.
It preserves scenery, but under-edits relative to the brisk middle montage and
cannot propose its lyrical script layer because trustworthy lyric semantics and
music structure are missing. No evidence supports handwritten/location typography.

Friends produces 25 intervals. Plausible relationships: B-roll at 20.96 s around
room/eye-reaction semantics; return to primary at 31.16 s near the actual return
at 31.28 s; restrained serif emphasis around fear/understood. Failure: cut at
9.18 s while the reference returns to speaker; stay on primary at 41.28 s while
the reference uses solitary imagery; return at 46.92 s while the reference moves
into emotional-payoff B-roll. It often returns too soon when a lexical concept
disappears across a beat boundary, fragmenting an idea.

## Failure taxonomy and decision

- Under-editing: Travel; weak rhythm input and lack of lyrical semantics.
- Semantic misunderstanding: lexical cues miss shared-experience paraphrases.
- Shot-context mismatch: inventory lacks current facial expression, gaze and
  shot quality; presence of a face is not proof of an emotional facial moment.
- B-roll too generic: people/reaction concepts lack purpose-specific detail.
- Over-editing/short holds: beat-level novelty and return logic oscillate without
  discourse memory; minimum duration applies to departure, not all returns.
- Typography mismatch: lyric/script/concept-title nuance is absent.
- Music uncertainty: no separated/validated music; cannot claim timing improvement.
- Prosody uncertainty: intents respond in synthetic tests but perceptual benefit
  is not measured, and these references have small relative acoustic variations.
- Missing emotional context/world knowledge: lexical fear is not a sufficient
  reason to always preserve a face or choose serif.

The planner independently proposes some meaningful candidates, but does not yet
reliably decide when to stay/cut, understand discourse, or choose rich typography.
It recognizes simple visualizable concepts and supports restraint. The strongest
agreements are broad caption roles and some return/concept moments, not a complete
human-like editing strategy. Largest blocker: trustworthy semantic/visual context
over time, including discourse continuity and source evidence. Do not generate a
full edit yet. Next: evaluate sustained B-roll intent and return hysteresis across
complete semantic ideas, plus reviewed music/lyric validity, on these same inputs.

## Future execution boundary

`ContentCategory -> StyleProfile` supplies identity; normalized transcript and
semantic hero analysis supply beats/emphasis; prosody supplies continuous intent;
music and vision supply timing/spatial constraints. Planner combines them.

Proposed interface only:

```python
EditCompiler.compile(plan, assets, style_profile, alignment, safe_regions)
# -> ExecutionPlan(subtitle_tracks, shot_requests, transition_requests,
#                  audio_mix_requests, diagnostics)
```

Compiler validates durations, overlap, assets, safe regions and identity before
dispatch to SubtitleRenderer/BrollComposer/TransitionRenderer/AudioMixer. Missing
assets should produce an explicit hold fallback. Neither compiler nor renderer
should infer creative intent again. No execution layer is implemented here.

## Reproduction and verification

```
python -m scripts.evaluate_creative_planner outputs/creative_editing/travel/timeline.json --output-dir outputs/creative_planner/travel
python -m scripts.evaluate_creative_planner outputs/creative_editing/friends/timeline.json --output-dir outputs/creative_planner/friends
```

Each output directory contains planner.json (restricted context plus decisions,
scores and metrics), planner.csv, planner_vs_reference.md/html and planned_points.jpg.
Contact-sheet images are reference illustrations selected after planning, not
inputs and not proposed footage retrieval results.

Planner runtimes: Travel .22 ms; Friends .82 ms. Load/context/compare before export
approximately 40/52 ms respectively. No expensive analysis repeated.
12 focused tests pass; full suite 557 tests pass. Tests cover serialization,
determinism, ordering, low confidence/restraint, semantic/prosody/music/visual
influence, B-roll/type intent, one-to-one matching, reference-field mutation
invariance and production isolation. Production unchanged; no commit or push.
