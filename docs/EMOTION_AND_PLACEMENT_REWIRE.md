# Magic Hour Captions — Authoritative Architecture and Migration Plan

**Status:** proposed, awaiting approval

**Placement follow-up:** [Scene-aware spatiotemporal placement migration](SPATIOTEMPORAL_PLACEMENT_ARCHITECTURE.md) now specifies the focused placement target and audits the current implementation. This document remains the earlier broader proposal; its future tracks and phases must not be read as implemented behavior.
**Supersedes:** all previous versions of this document
**Scope:** the complete caption intelligence, creative planning, layout, QA and rendering architecture for arbitrary video content, of arbitrary duration, on arbitrary delivery targets.

---

## 0. The governing principle

> **Analysis discovers evidence.**
> **DesignSystems define visual language.**
> **Creative planning converts evidence into authored intent.**
> **Layout resolves intent for a target.**
> **QA protects quality.**
> **Rendering executes the plan.**

No subsystem may casually cross those boundaries. Every architectural decision in this document is downstream of that sentence, and any future proposal that violates it should be rejected on that basis alone.

Two consequences worth stating up front, because they are the things the current system gets wrong:

- **Evidence is not a decision.** Emotion, prosody, speaker state, genre and occupancy are *evidence*. They may modify an authored visual language. They may not invent one. "Warm emotion therefore Allura" is a category error: it lets an analysis signal reach into the render layer and pick a font.
- **Intent is not geometry.** A CreativePlan says `SPEAKER_OUTBOARD`. A LayoutPlan says `x=812, y=344, w=396, h=118`. Conflating the two is why the same clip cannot currently be delivered 16:9 and 9:16 without re-planning, and why normalizing coordinates to 0..1 does not actually solve it.

---

## Part I — Empirical basis

This architecture is not speculative. It is derived from frame-level measurement of the comparison render shown in founder review, plus a full read of the current `src/` tree.

### 1.1 The founder review

The reviewed artifact was a 2564x720 side-by-side: left `Fixed Bottom-Center (Baseline)`, right `Speaker-Relative V2 (Montserrat + Allura)`, over a Smriti Mandhana interview clip, 59.8 s, 30 fps.

Verdict: **the right one looks better except when interrupted by modals.**

That sentence contains a compliment and a defect, and both are load-bearing. The speaker-relative direction is correct and should be preserved and promoted to a first-class DesignSystem. The defect is real, reproducible, and has a specific root cause.

### 1.2 Defect A — modal collision

At **t = 14.0s – 14.3s** the source video's burned-in YouTube subscribe card appears bottom-center. The caption at that moment is a two-line block:

```
          ambitious now
            than you        <- rendered directly on top of the white card
```

White text with a black halo, on a white card, with the card's own text visible through it. Near-illegible, and it reads as a rendering bug rather than a design choice. Automated scan of the right panel at 4 fps found caption ink intersecting a solid UI card at **t = 14.0, 14.25, 38.25, 40.5**.

The clip carries four distinct classes of burned-in graphic:

| graphic | position | behaviour |
|---|---|---|
| channel disclosure card ("This channel got money or free things to make this video") | top-left | persistent, whole clip |
| sponsor bug ("DELIVERED BY PORTER") | top-right | persistent, whole clip |
| subscribe card ("Raj Shamani Clips / SUBSCRIBE") | bottom-center | transient, ~37–41 s, recurring |
| player chrome (title bar, scrubber, CC/settings) | top and bottom bands | transient, ~0–1 s |

**Root cause.** The only signal that could have excluded the card is `clutter_map`, computed in `vision.py:265` as:

```python
clutter = cv2.Canny(gray, 100, 200)
```

A large flat white card has near-zero interior edge density. `placement.py` scores it with `CLUTTER_UNSAFE_THRESHOLD = 0.65` at weight `0.20`. The card is not merely missed; it scores as one of the *cleanest* regions in the frame and is therefore *attractive* to the placement planner.

The system has an edge detector and is missing its inverse: a flat-region detector. That is the entire mechanism of the founder-visible failure.

### 1.3 Defect B — placement jitter

Bright-stroke centroid tracking on the right panel, whole clip:

| metric | measured | target |
|---|---|---|
| median vertical centroid move / second | ~22 px @360p (**~45 px @720p**) | < 8 px within a stability scope |
| median horizontal move / second | ~45 px @360p (**~91 px @720p**) | 0 within a stability scope |
| seconds with vertical move > 40 px @720p | 32 of 59 | < 5 |
| minimum left inset observed | 23 px of 641 (**3.6%**) | >= 5% |

Concrete case, three consecutive captions inside one sentence, identical shot, speaker essentially still:

| t | caption | position |
|---|---|---|
| 39.3 | `I` | left, upper |
| 40.3 | `I was 13,` | left, upper, shifted |
| 41.3 | `14,` | left edge, **~290 px further left, ~130 px lower** |

**Root cause.** `podcast_placement.py:_speaker_adjacent_coordinate` recomputes a *continuous* coordinate per caption:

```python
target_center_y = y0 + self.video.height * height_fraction * 0.42
y = round(target_center_y - height / 2)
x = max(self.layout.margin_x, min(x, self.video.width - self.layout.margin_x - width))
```

`y0` and `height_fraction` are medians over *that caption's* sampled frames. Any lean, gesture or segmentation wobble moves them. Anchor hysteresis exists (`select_stable_anchor`, `PLACEMENT_CHANGE_THRESHOLD`) but applies only to *named* anchors, and the speaker-adjacent path emits free coordinates, bypassing it entirely.

The `max(margin_x, ...)` clamp is separately the edge-hugging bug: when the speaker sits near frame left the computed x goes negative, is clamped flat, and the block jams against the border with no re-layout.

### 1.4 Defect C — side flip-flop

Captions alternate left/right between adjacent captions inside a single speaker turn. `podcast_placement.py` calls `extract_frame_persons(frame.person_map)` and takes `[0]`. In a two-person podcast that is an arbitrary blob, re-picked per caption. "Speaker-relative" currently means "relative to whichever segmentation component sorted first."

### 1.5 Defect D — accent overuse

Emotional expression in the reviewed clip is exactly one device: gold + Allura on a single word. It fires on `specific`, `believe`, `secrets`, `believer`, `mentor?`, `Amritha`, `wings`, `changed` — roughly every second or third caption, and identically on a tender memory (`wings`), a technical qualifier (`specific`) and a question (`mentor?`).

At that frequency the device stops reading as meaning and starts reading as a font glitch.

**Root cause.** The emotion model is a four-value `Tone` enum (`core/models.py`), a hand-written `creative_profile.py:EMOTIONAL_WORDS` frozenset, and a prosody nudge clamped to roughly ±6% (`prosody.py: _clamp(..., 0.94, 1.06)`). A keyword matcher and a scale wobble cannot express the brief.

### 1.6 Structural findings from the code read

- 89 modules under `src/`, **68 reachable** from `pipeline.py` / `cli.py`. `_3_creative/motion/creative_motion.py` (269 lines) states in its own docstring that it is not imported by production.
- **Ten modules** under `_3_creative/style/` independently mutate overlapping `StyleConfig` fields: `presets`, `style_profiles`, `style_selector`, `style_library`, `style_resolver`, `styles`, `creative_style`, `caption_style_presets`, `template_registry`, `podcast_short_form`. Plus `planning/caption_treatment_director.py` and `planning/creative_planning/planner.py`. This is the direct cause of default drift between CLI, web and notebook.
- `renderer.py:_render_v3` composites a black halo at a hardcoded `alpha 215`, `blur 0.08 * font_size`, unconditionally, regardless of background. This is why the 14 s frame looks broken rather than merely misplaced.
- `compositor.py` writes one full-resolution RGBA PNG **per state** to disk and concat-demuxes them, and forces `render_fps = max(30, round(video_info.fps))`, mangling 23.976 / 25 fps sources.
- `--ai-creative` and `--ai-vision` default `True`, resolving to Ollama `llama3.2` + `moondream` at `localhost:11434` (`provider.py`), which is absent from `requirements.txt`, not preflight-checked, and silently falls back after paying full latency.
- Duration-based routing (`short-clip <= 60s` vs `long-form`) is a hard styling boundary. It is removed in this architecture.

### 1.7 Measurement method

Right panel cropped from the 2564x720 comparison, downscaled to 641x360, sampled at 1 fps and 4 fps. Caption ink isolated as bright low-saturation pixels minus large solid blobs (5x5 erosion then 9x9 dilation removes UI cards while preserving thin glyph strokes), then connected components filtered to 8–900 px. Modal collision detected by intersecting the thin-stroke mask with bounding boxes of solid blobs > 1200 px.

Some bright non-caption objects (microphone, kettle) leak into the centroid, so **treat drift figures as indicative, not exact**. The 14 s collision and the 39–41 s mid-sentence jump were confirmed by direct inspection of full-resolution frames.

This measurement harness should be promoted into `qa/` as the seed of RenderQA (§12.3).

---

## Part II — Target architecture

## 2. Pipeline

```
SOURCE + TargetProfile(s)
        │
        ▼
┌───────────────────────────────────────────────────────────┐
│ CANONICAL SPEECH PLAN            (immutable, authoritative)│
│   transcript · aligned words · word timing · semantic spans│
└───────────────────────────────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────────────────────────────┐
│ ANALYSIS BUNDLE                  (evidence only, cacheable)│
│   ShotTrack · PersonTrack · FaceTrack · ActiveSpeakerTrack │
│   OccupancyTrack · AudioSceneTrack · ProsodyEvidence       │
│   AffectEvidence · DiscourseEvidence · CameraMotionTrack   │
│   ColorTrack · ContentProfile                              │
│   keyed by AnalysisManifest                                │
└───────────────────────────────────────────────────────────┘
        │
        ▼
   CREATIVE CONTEXT          (normalized evidence the creative layer may read)
        │
        ▼
┌───────────────────────────────────────────────────────────┐
│ DESIGN SYSTEM  +  CREATIVE RESOLVER                       │
│   DesignSystemRegistry → DesignSystem (versioned identity) │
│   TreatmentModifiers ← affect/discourse/prosody/prominence │
│   CreativePlanCompiler (deterministic, authoritative)      │
└───────────────────────────────────────────────────────────┘
        │
        ▼
   CREATIVE PLAN             (resolution-independent authored intent + provenance)
        │
        ├──► PlanQA ──► bounded repair
        ▼
   TARGET-SPECIFIC LAYOUT RESOLUTION
     CreativePlan × TargetProfile × font metrics × DeliverySafeAreaProfile
        │
        ▼
   LAYOUT PLAN               (exact measured geometry for one target)
        │
        ├──► LayoutQA ──► bounded repair
        ▼
   DETERMINISTIC RENDER
        │
        ├──► RenderQA
        ▼
   OUTPUT + QAReport + provenance
```

One CreativePlan may produce many LayoutPlans. A 16:9 and a 9:16 delivery share intent and diverge at layout, which is the only place aspect ratio can honestly be resolved.

## 3. Canonical Speech Plan

**The creative layer may never mutate canonical speech.**

```python
CanonicalSpeechPlan
  schema_version: str
  language: str
  words: tuple[CanonicalWord, ...]     # index is the stable identity
  segments: tuple[Segment, ...]        # ASR-native segmentation
  semantic_spans: tuple[SemanticSpan, ...]
  provenance: SpeechProvenance         # asr model/version, alignment version, config hash

CanonicalWord
  index: int
  text: str
  start: float
  end: float
  confidence: float
  alignment_source: str                # "asr" | "forced" | "supplied"
```

Creative segmentation happens downstream, in `PresentationPhrasePlan` (§7.1), and every presentation phrase carries `source_word_indices` back into the canonical plan. Artistic chunking never moves into ASR, and emotion-aware creativity never depends on rewriting transcription chunks.

This also means: **font choice, accent choice and placement can never alter transcript text, word timing or semantic spans.** Exports (SRT, VTT, ASS) derive from the canonical plan, so a styled render and its subtitle file can never disagree.

## 4. AnalysisBundle and caching

### 4.1 Contents

Every entry is *evidence*, never a styling decision.

| track | contents | detector notes |
|---|---|---|
| `ShotTrack` | shot boundaries, transition type (cut/dissolve), shot ids | TransNetV2 (MIT, verified) with a histogram fallback |
| `PersonTrack` | person boxes linked across frames, track ids, per-track size/position series | YOLO-seg + IoU linking |
| `FaceTrack` | face boxes, head bands, per-track continuity | YuNet; must actually ship (see §4.5) |
| `ActiveSpeakerTrack` | `ActiveSpeakerInterval` list with `speaker_confidence` | §6 |
| `OccupancyTrack` | sparse time-bound typed regions | §5 |
| `AudioSceneTrack` | speech / music / silence / SFX segmentation, integrated loudness, beat grid and tempo where music is present | enables music-driven DesignSystems |
| `ProsodyEvidence` | per-word and per-phrase F0, RMS, rate, pause, spectral tilt, **per-speaker baselines** | §8.1 |
| `AffectEvidence` | valence, arousal, confidence, sources | §8.2 |
| `DiscourseEvidence` | certainty, question, hedge, pivot, landing strength, confidence | §8.3 |
| `CameraMotionTrack` | static / pan / tilt / zoom / handheld-shake classification per shot | placement and motion grammar both need it |
| `ColorTrack` | dominant palette and luminance statistics per shot region | palette harmony + contrast planning |
| `ContentProfile` | format, category, pace, visual density, aspect intent | existing classifier, migrated |

`AudioSceneTrack`, `CameraMotionTrack` and `ColorTrack` are what let this system handle content that is not an interview: a music edit, a product film, a gameplay clip, a travel montage. They are evidence a DesignSystem may or may not consume.

### 4.2 AnalysisManifest and cache key

> **Implemented Phase 1A subset:** production now has a Layer 1
> `AnalysisManifest` and content-addressed, safe NPZ replay for the existing
> `FrameAnalysis[]`. It deliberately does not introduce the future
> `AnalysisBundle` or any other Phase 1B architecture. See
> [PHASE_1A_ANALYSIS_CACHE.md](PHASE_1A_ANALYSIS_CACHE.md) for the exact current
> manifest, invalidation rules, diagnostics, and measured benchmark.

Caching by `sha256(source) + analysis_version` is not sufficient; it silently serves stale evidence when a detector config changes.

```python
AnalysisManifest
  schema_version: str
  source_hash: str                     # sha256 of source bytes
  asr: {model, revision, compute_type, language, vad_config}
  alignment: {algorithm, version, config}
  shots: {detector, version, threshold}
  people: {model, weights_sha, confidence, sampling_fps, long_side}
  faces: {model, weights_sha, confidence}
  active_speaker: {algorithm, version, weights_sha | null, thresholds}
  occupancy: {detector_id: {version, thresholds} for each enabled detector}
  audio_scene: {version, config}
  prosody: {version, config}
  affect: {provider_id, version, lexicon_id | model_sha, config}
  discourse: {version, config}
  camera_motion: {version, config}
  color: {version, config}

cache_key = sha256(source_hash + canonical_json(AnalysisManifest))
```

`canonical_json` means sorted keys, fixed float formatting, no whitespace variance.

**Invariants:**
- Changing DesignSystem, recipe, typography, accent budget, platform target or aspect ratio **must not** invalidate the AnalysisBundle.
- Changing any analysis algorithm, model, weight file or threshold **must** invalidate it.
- Analysis artifacts are serializable, inspectable and replayable. `analysis inspect <key>` dumps every track for debugging.

This is the single biggest iteration-speed win available. Today every creative tweak re-transcribes.

### 4.3 Sparse representation

`OccupancyTrack` and friends store **sparse time-bound regions**, not dense per-frame masks. A 60-minute video must not materialize a mask tensor. Dense maps exist only transiently inside a detector's sampling window and are discarded.

### 4.4 Bounded state, honestly stated

The **placement planner** operates on bounded local state: current shot, current speaker turn, current occupancy regime, previous placement. Its memory is O(1) in video duration.

The **upstream stack is not O(1)** and this document does not claim it is. ASR, alignment and frame sampling scale with duration. What we guarantee is that they scale *linearly with bounded peak memory* via streaming and chunked processing, and that no stage requires the whole video resident. Long-video support is a memory-profile requirement, not a hand-wave.

### 4.5 Model and asset supply is part of the architecture

`assets/models/` does not currently exist, so YuNet face detection runs permanently on the "conservative upper-person fallback" branch (`vision.py:197`), and `.gitignore` excludes `*.pt` and `*.onnx` with no fetch script. Face safety is therefore currently unenforced.

Required: a `magic-hour setup` command that fetches every model into `assets/models/` with SHA-256 verification, records those hashes into the AnalysisManifest, and a `--strict` mode that **fails** rather than degrading when a model is absent. A detector that silently degrades cannot be reasoned about.

## 5. OccupancyTrack

### 5.1 Contract

```python
class OccupancyClass(IntEnum):
    FREE      = 0
    COSTLY    = 1
    FORBIDDEN = 2

OccupancyRegion
  rect: RectF                  # normalized to source frame
  kind: str                    # face | person | modal | lower_third | burned_text
                               # | logo | high_motion | high_clutter
  cls: OccupancyClass
  confidence: float            # 0..1, heuristic score, not a calibrated probability
  t_start: float
  t_end: float
  detector_id: str
  evidence: dict               # detector-specific, for provenance and debugging

OccupancyTrack
  schema_version: str
  regions: tuple[OccupancyRegion, ...]
  def active(t0, t1, min_cls) -> list[OccupancyRegion]
```

The contract is fixed. Detectors are plugins behind it, so a future VLM or OCR detector can be added without touching any consumer.

### 5.2 Detector registry

```
PersonOccupancyDetector
FaceOccupancyDetector
MotionOccupancyDetector
ClutterOccupancyDetector
PersistentOverlayDetector
TransientCardDetector
BurnedTextDetector
(future) VLMSceneDetector
```

Each emits `OccupancyRegion + confidence`. None of them decides placement.

### 5.3 PersistentOverlayDetector must be shot-aware

The naive approach — low temporal variance across the whole video means overlay — is wrong and would classify a static wall, a locked-off chair or a stationary subject as a burned-in graphic. In the reviewed clip the studio background is black and near-static; a naive detector would flag most of the frame.

Correct discrimination ladder:

| evidence | confidence | class |
|---|---|---|
| region is pixel-stable **and recurs with near-identical geometry and appearance across >= 2 distinct shots** | high (>= 0.80) | FORBIDDEN |
| region is pixel-stable within a shot **and** has a strong rectangular or alpha-composited border **and** a text detection lands inside it | medium (0.50–0.80) | COSTLY, heavily weighted |
| region is pixel-stable within a single shot, no other corroboration | low (< 0.50) | soft cost only |

Cross-shot recurrence is the discriminator that separates a sponsor bug from a wall. In a genuinely single-shot video, no region reaches high confidence from persistence alone, which is the correct conservative answer.

### 5.4 TransientCardDetector needs multiple signals

A flat rectangle alone is not a modal. Require the conjunction of:

1. **Flat interior**, low mean absolute gradient over a ~15 px window (the inverse of the Canny signal the current system relies on)
2. **Rectangularity** of the contour above ~0.88 against its bounding box
3. **Plausible geometry**, area between roughly 0.4% and 25% of frame, aspect 1.5–9
4. **Temporal onset/offset**, a contiguous present run of >= 0.5 s bounded by absence, which is also where `t_start` / `t_end` come from
5. **Corroboration**, at least one of: a text detection inside, a saturation/luminance discontinuity against surroundings, or recurrence of the same geometry elsewhere in the timeline

Confidence is a weighted combination. Only the high tier becomes FORBIDDEN. This prevents one noisy frame from permanently poisoning a good region.

### 5.5 BurnedTextDetector

Pre-existing on-screen text is caption-hostile even outside a card. **PaddleOCR / RapidOCR detection stage is Apache-2.0 (verified)**; the PP-OCRv5 mobile detector is roughly 8 MB and runs in tens of milliseconds per sampled frame on CPU. We need detection polygons only, not recognition, which halves the cost. An MSER + stroke-width fallback covers the no-model case.

## 6. ActiveSpeakerTrack

This is **shared Layer 1 understanding**, not podcast placement logic. It lives under `understanding/speaker/` and is consumed by placement, prosody baselining, affect baselining, future speaker-specific typography, dialogue turn detection, quote cards and camera-aware editing.

### 6.1 Types

```python
PersonTrack        # id, boxes over time, shot_id, continuity score
FaceTrack          # id, boxes over time, linked person_track_id
ActiveSpeakerInterval
  t_start, t_end
  person_track_id: str | None
  shot_id: str
  speaker_confidence: float      # heuristic evidence score, uncalibrated
  reason: tuple[str, ...]
ActiveSpeakerTrack
  intervals: tuple[ActiveSpeakerInterval, ...]
```

### 6.2 Screen side is not identity

`left speaker` and `right speaker` are **shot-relative geometry labels**, not persistent human identity. A hard cut can put the same person on the opposite side. No face recognition or re-identification is in scope for this milestone.

Therefore: track the **active visible speaker within the current shot and turn**, and invalidate all spatial identity assumptions at every hard cut. Track ids do not survive cuts.

### 6.3 Scoring: deterministic evidence, not correlation alone

Audio-envelope × mouth-motion correlation is useful but insufficient. Confounders in real footage: camera motion, head movement, laughter, gestures, another person moving, compression artifacts, and reaction shots where the speaker is off-screen entirely.

The default deterministic scorer combines, per candidate track over the window:

| feature | role |
|---|---|
| face presence and face-track continuity | gate — no face, no candidacy at full weight |
| face-normalized mouth/jaw motion energy (normalized by face box size) | primary |
| mouth motion **relative to that person's own head/face rigid motion** | rejects head nodding and camera shake |
| alignment with speech intervals from the canonical plan and `AudioSceneTrack` | primary |
| track continuity across the window | stabilizer |
| previous same-shot speaker state | hysteresis |
| margin over the runner-up candidate | decides confidence |

Decision rule: pick the top candidate only if its margin over the runner-up exceeds a threshold. **If ambiguous, preserve the existing same-shot speaker state rather than inventing a speaker.** Reset at hard cuts. If no candidate is credible (off-screen speaker, reaction shot), emit `person_track_id = None` with low confidence and let placement fall back.

These scores are heuristic. They are **not** called probabilities anywhere in the codebase or diagnostics unless and until they are calibrated against labelled data.

**Upgrade path:** `Light-ASD` (Junhua-Liao/Light-ASD) is **MIT-licensed (verified)**, 1.0M parameters, 0.6G FLOPs, 94.1% mAP on AVA-ActiveSpeaker, 0.1–4.5 ms per frame. It slots in behind the same `ActiveSpeakerProvider` interface as a higher-accuracy backend with no consumer changes. Verify the weight file's own provenance and training-data terms before shipping it commercially; the code licence and the weight licence are separate questions.

### 6.4 Two confidences, never merged

```
speaker_confidence    # how sure we are who is speaking
placement_confidence  # how sure we are that a good caption region exists near them
```

These are orthogonal. We can be certain who is speaking and have nowhere safe to put text (tight close-up, busy background, modal active). We can be uncertain about the speaker while having an excellent neutral region. Collapsing them into one opaque score destroys the information the repair loop needs.

## 7. Creative layer

### 7.1 PresentationPhrasePlan

Creative segmentation over canonical speech, never instead of it.

```python
PresentationPhrase
  id: str
  source_word_indices: tuple[int, ...]   # into CanonicalSpeechPlan
  t_start, t_end: float                  # derived, bounded by canonical timing
  prominence: float
  landing_index: int | None
  boundary_reason: tuple[str, ...]
```

Segmentation objectives, in priority order:

1. Prefer boundaries at prosodic pauses above ~180 ms over fixed word counts
2. Never orphan a list item — `I was 13, / 14, / 15` is exactly the failure visible at 40–41 s
3. Never split a hedge from its clause
4. Keep an accent candidate span together with its semantic head
5. Respect reading-rate limits from the active DesignSystem

Canonical speech is untouched. The same canonical plan can produce different presentation phrasings under different DesignSystems, which is correct: a kinetic social edit and a cinematic documentary should not phrase identically.

### 7.2 Placement intents — a semantic vocabulary

Layer 3 emits **intent**, not coordinates and not lattice cells.

```
SPEAKER_OUTBOARD          # beside the speaker, away from frame center
SPEAKER_INBOARD           # beside the speaker, toward frame center
FACE_LOWER_LEFT
FACE_LOWER_RIGHT
TORSO_OUTBOARD
BETWEEN_SPEAKERS
LOWER_ASSOCIATED          # below and associated with the speaker
NEGATIVE_SPACE_LEFT
NEGATIVE_SPACE_RIGHT
CENTER_SAFE
BOTTOM_CENTER_SAFE        # universal fallback, always legal by construction
```

The intent list is extensible per DesignSystem. A kinetic system may declare additional intents (`HORIZON_ALIGNED`, `SUBJECT_OVERLAP_BEHIND`); a conservative one may restrict itself to two.

The **layout resolver** maps intent to geometry for a specific target. A slot lattice is *one legal implementation strategy* inside the resolver. It is not the artistic vocabulary and it must never leak upward into the CreativePlan.

### 7.3 Stability scope

Stability is not "one slot per shot." A speaker can change during a single continuous two-person shot, and the caption should move with the turn.

```python
StabilityScope = (shot_id, speaker_turn_id, occupancy_regime_id)
```

`occupancy_regime_id` increments when the set of FORBIDDEN regions changes materially — Jaccard similarity of the active region set falling below a threshold. A subscribe card appearing is a regime change; a person shifting 20 px is not.

Within a scope the resolved region is **held**. It may change only when:

- the current placement becomes illegal
- the caption does not fit
- a strong occupancy change occurs (regime boundary)
- the active speaker changes
- the shot changes

Geometry may adjust *minimally* within a scope for fitting — a few pixels of vertical nudge to accommodate a taller block — but must not visibly drift. The QA drift metric (§12.2) enforces this numerically.

### 7.4 Interval-union exclusion with confidence tiers

**Keep this rule. It is the core of the modal fix.**

> A caption must not be assigned a region that becomes high-confidence FORBIDDEN at any instant during its display interval, including the relevant hold tail.

```
confidence >= 0.80   → hard exclusion
0.50 – 0.80          → strong cost, effectively avoided unless nothing else qualifies
< 0.50               → soft cost
```

Plus a temporal-support requirement: a region needs confirmation in >= 2 sampled frames before it can reach the hard tier. One noisy detection must never make a valid region permanently illegal.

**Why interval-union beats reacting.** Two failure modes exist and this kills both:

1. Caption placed where a modal *will* appear → the 14 s frame. Fixed, because the union already contains the card at plan time.
2. Caption moves mid-display because a modal appeared → a jump the viewer reads as a glitch. Fixed, because the caption never needed to move.

The current reactive architecture can only ever produce one or the other.

### 7.5 TreatmentModifiers — evidence influences, never selects

Affect and discourse produce **bounded abstract modifiers**. They never name a font, a colour, an effect or a transition.

```python
TreatmentModifiers
  weight_delta: float        # bounded, normalized
  tracking_delta: float
  scale_delta: float
  hold_delta: float
  reveal_energy: float       # 0..1
  motion_energy: float       # 0..1
  accent_eligibility: float  # 0..1
  emphasis_span: tuple[int, ...] | None
  confidence: float
  reason: tuple[str, ...]
```

The **DesignSystem** decides how each modifier is expressed. `motion_energy = 0.9` may mean harder cuts in `CINEMATIC_KINETIC_EDITORIAL` and faster word stagger in `SOCIAL_ENERGETIC_V1`. Both are correct within their own identity.

Explicitly forbidden as global rules: *anger implies shake*, *warmth implies Allura*, *sadness implies fade*. Those are DesignSystem-local expressions of abstract modifiers, and only that.

### 7.6 Accent allocation — corrected algorithm

A greedy pass whose adjacency test depends on score-sorted iteration order produces different results for equal-scoring candidates depending on tie-break order. That is non-deterministic in practice and wrong in principle.

Use **exact DP over the timeline**:

```
candidates = presentation phrases passing eligibility gates
             (span length, phrase suitability, layout safety, affect/discourse floor)

K       = floor(budget_ratio * n_captions)              # DesignSystem parameter
min_gap = minimum unaccented captions between accents   # DesignSystem parameter

dp[i][k] = max total score using the first i captions with k accents,
           where selecting caption i forbids selections in (i - min_gap, i)

Recurrence:
  dp[i][k] = max( dp[i-1][k],                                  # skip i
                  dp[i - min_gap - 1][k-1] + score[i] )        # accent i
```

Deterministic, order-independent, and exactly respects budget, min-gap, one-span-per-caption and timeline order. Tie-breaks resolve by ascending caption index, stated explicitly.

Diagnostics must record, per caption: selected or rejected, score, and rejection reason (`below_threshold`, `budget_exhausted`, `min_gap_violation`, `layout_unsafe`, `span_unsuitable`).

### 7.7 Motion and transition grammar belongs to the DesignSystem

Whether a caption **hard cuts**, **cross-fades** or **eases** between presentation states is DesignSystem motion grammar. Placement infrastructure selects geometry and says nothing about transitions.

`PODCAST_EDITORIAL_V1` may prefer a short fade. `CINEMATIC_KINETIC_EDITORIAL` explicitly prefers hard cuts. Encoding one transition globally inside the placement layer would make the second system impossible to build.

### 7.8 Timing is a constrained presentation layer

Creative timing may adjust hold extension, reveal timing and blank pre-roll. It may **never**:

- expose a word before its canonical onset
- overrun the next spoken phrase
- create illegal overlap with another caption
- cross a scene or occupancy boundary without revalidation

Every timing adjustment is validated against the canonical plan and the occupancy track before it enters the CreativePlan. PlanQA re-checks it.

### 7.9 Contrast intent → ContrastPlan

The renderer must not decide halo behaviour internally. Today it hardcodes `alpha 215`, `blur 0.08 * font_size` regardless of background, which is precisely why white text over a white subscribe card produced a black-haloed mess rather than a merely misplaced caption.

```python
ContrastPlan
  mode: str            # light_on_dark_halo | dark_on_light_support | backplate | heavy_outline
  ink: str
  halo_alpha: int
  plate_alpha: int
  plate_tint: str | None
  measured: {min_ratio, p10_ratio, median_ratio, samples, sample_window}
```

Computed from **spatial and temporal** background sampling over the intended caption region across its interval, using conservative statistics: evaluate against the worst-decile (p10) background luminance, not the median of a single patch. Thresholds are **DesignSystem and text-size configurable**, not universal constants; large display type legitimately needs less contrast headroom than small body text. The default floor is a 4.5:1 body / 3.0:1 accent starting point, overridable per system with the override recorded in provenance.

If the chosen mode cannot reach its floor, escalate: halo → heavy outline → backplate. QA reports the measured ratio either way.

This alone would have made the 14 s frame acceptable even if placement had still collided.

### 7.10 Provenance is mandatory

Every significant CreativePlan decision carries a machine-readable reason.

```json
{
  "caption_id": "p_0142",
  "accent": {
    "treatment": "editorial_script",
    "span": [3, 4],
    "reason": ["primary_semantic_span", "positive_low_arousal",
               "prosodic_landing", "accent_budget_available"],
    "score": 0.81,
    "rejected_alternatives": [
      {"span": [1], "reason": ["min_gap_violation"]}
    ]
  },
  "placement_intent": {
    "intent": "SPEAKER_OUTBOARD",
    "reason": ["active_speaker_right", "left_negative_space_clear",
               "mouth_region_forbidden", "same_turn_stability"],
    "speaker_confidence": 0.78,
    "placement_confidence": 0.91,
    "rejected_intents": [
      {"intent": "BOTTOM_CENTER_SAFE", "reason": ["modal_forbidden_0.91", "t=37.2-41.0"]}
    ]
  }
}
```

This serves debugging, QA, evaluation, the future plan editor UI, and model-assisted analysis. A creative decision that cannot be inspected cannot be improved, defended in review, or regression-tested.

## 8. Affect and Discourse

### 8.1 Prosody, baselined per speaker

Every prosodic statistic is z-scored against **that speaker's own baseline**, derived from `ActiveSpeakerTrack`. A global baseline is meaningless in a mixed-voice podcast, which is exactly the reviewed clip. Where speaker attribution is unavailable, fall back to a rolling local baseline and lower confidence accordingly.

### 8.2 AffectState

```python
AffectState
  valence: float      # -1 .. +1
  arousal: float      #  0 .. 1
  confidence: float
  sources: tuple[str, ...]
```

Evidence providers behind an interface:

```python
class AffectEvidenceProvider(Protocol):
    id: str
    version: str
    def evaluate(self, phrase, prosody, audio, lexicon) -> AffectState: ...
```

**Default provider: acoustic DSP + optional lexicon.** F0 mean/range/terminal slope, RMS, speaking rate, pause structure and spectral tilt drive arousal and weak valence; a lexicon, where licensed, drives valence and lexical arousal with negation flipping inside a 3-token window and intensifier scaling.

**Licensing — verified, and it constrains the design:**

- **NRC-VAD** (~20k terms) is released for **non-commercial research and educational use only**. Commercial use requires contacting NRC, and a nominal one-time licensing fee may apply. **Do not commit it to a commercial product repository.** If we want it, buy the licence first and record it in `THIRD_PARTY_NOTICES`.
- **Warriner et al. 2013** (13,915 lemmas) is journal supplementary material with **ambiguous redistribution terms**; some aggregators redistribute derived versions under CC BY 4.0. Not clean enough to assume.
- **Model-based dimensional SER is also encumbered.** `audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim`, the standard open valence/arousal/dominance model, is **CC BY-NC-SA 4.0** and its own card states research use only, with a separate commercial licence available from audEERING. SpeechBrain's IEMOCAP model inherits IEMOCAP's research terms.

**Therefore:** ship **no lexicon and no SER model by default**. The DSP-only provider has no licensing surface and is the default. Lexicon and model providers are optional, flag-gated, and the chosen provider id and its licence are recorded in the AnalysisManifest and in `THIRD_PARTY_NOTICES`. Building a small internal accent-relevant lexicon (a few thousand curated terms with in-house ratings) is a tractable task and removes the dependency entirely. Do not let a convenient research resource create licensing debt on a commercial product.

### 8.3 DiscourseState

Stance signals are not emotions and must not be modelled as valence/arousal.

```python
DiscourseState
  certainty: float          # hedged .. assertive
  question: bool
  hedge_spans: tuple[tuple[int, ...], ...]
  pivot_index: int | None
  landing_strength: float
  confidence: float
```

Signals: hedges (`I think`, `kind of`, `maybe`, `sort of`), contrast markers (`but`, `actually`, `however` — the clause *after* the pivot carries the weight), absolutes and superlatives, terminal punctuation, terminal F0 slope.

`maybe`, `actually`, `a question` and `certainty` belong here. Forcing them into a valence/arousal vector is the modelling error that makes a hedge and a sad statement look identical to the resolver.

### 8.4 Resolution

```
AffectState + DiscourseState + semantic prominence + prosody + DesignSystem
        ↓
   TreatmentModifiers        (§7.5, bounded, abstract)
        ↓
   DesignSystem expression   (fonts, motion, transitions, accent treatment)
```

When combined confidence falls below a floor, emit neutral modifiers. The system should be quiet when it does not know, not loud and wrong.

## 9. DesignSystems

### 9.1 What a DesignSystem is

A DesignSystem is **stable authored visual grammar**, versioned and registered. It is the only authority on visual identity.

```python
DesignSystem
  id: str                          # "PODCAST_EDITORIAL_V1"
  version: str
  production: bool
  tokens: DesignTokens             # type scale, palette roles, spacing, motion curves
  typography: TypographyContract   # roles → font families/instances, casing, tracking policy
  accent: AccentPolicy             # treatment, budget, min_gap, eligibility gates
  placement: PlacementPolicy       # legal intents, stability budget, safe insets
  motion: MotionGrammar            # transitions, reveal curves, energy mapping
  timing: TimingPolicy             # CPS ceiling, min duration, hold policy
  contrast: ContrastPolicy         # floors by text size, preferred modes
  modifier_map: ModifierExpression # how TreatmentModifiers become visual parameters
  quality_gates: QualityGates      # this system's own QA budgets
```

`DesignSystemRegistry` resolves by id and version. Selection precedence, strict:

```
explicit user selection
  > project / brand default
    > automatic selection from CreativeContext
      > GENERIC_SAFE_V1
```

`GENERIC_SAFE_V1` is a mandatory always-legal baseline: bottom-center-safe, high contrast, conservative timing, no accents. Any content, any aspect, any target. It is the guaranteed fallback and the reference implementation of the contracts.

### 9.2 PODCAST_EDITORIAL_V1 — the first full vertical slice

This is the promotion of the Speaker-Relative V2 work the founder responded positively to, into the new architecture. It is not temporary logic to be rewritten later.

**Typography contract**

```
BODY                          Montserrat SemiBold
EDITORIAL / EMOTIONAL ACCENT  Allura
```

Rules, non-negotiable within this system:

- Montserrat SemiBold is the stable conversation and readability identity.
- Allura is an **optional editorial accent**, never the body.
- **Never render a full caption in Allura.**
- **At most one Allura span per caption.**
- Allura uses natural script-friendly casing. **Never forced to ALL CAPS.**
- **No artificial positive tracking on Allura.** Connected-script glyphs break. The tracking engine must be font-aware (§11.1).
- If the selected span is too long, unsafe, or fails readability, **keep Montserrat SemiBold**. Falling back to the body font is always a valid outcome.
- Font choice never alters transcript text, word timing or semantic spans.

**Allura eligibility** is the conjunction of semantic importance, affect/discourse evidence, accent budget, phrase suitability and layout safety. Not a handwritten word list.

**Initial parameters** (DesignSystem parameters, not universal laws):

```
accent.budget_ratio          = 0.20 – 0.25
accent.max_spans_per_caption = 1
accent.min_gap               = 1      # >= one unaccented caption between accents
placement.legal_intents      = [SPEAKER_OUTBOARD, SPEAKER_INBOARD, LOWER_ASSOCIATED,
                                NEGATIVE_SPACE_LEFT, NEGATIVE_SPACE_RIGHT,
                                CENTER_SAFE, BOTTOM_CENTER_SAFE]
placement.switch_budget      = low    # this system values stability highly
placement.safe_inset         = 0.05
motion.transition            = short_fade
timing.cps_ceiling           = 20
timing.min_duration_s        = 0.8
```

Measured against the reviewed clip, accent density was roughly 0.35–0.50. The target is 0.20–0.25. **This alone is the largest single visual improvement available**, and it requires no new render primitive: the same device, used less often and more precisely, stops reading as a font bug and starts reading as a deliberate beat.

**There is no 60-second rule.** Duration may remain descriptive evidence inside `ContentProfile`. It is never a hard styling boundary. A 45-second clip and a 90-minute episode of the same content type get the same DesignSystem; placement adapts through bounded local state, not a duration switch.

### 9.3 CINEMATIC_KINETIC_EDITORIAL

The existing Day 17 work is preserved. Its generic concepts migrate into the `DesignSystem` / `CreativePlan` / `LayoutPlan` contracts rather than being discarded or left as a parallel stack.

It stays **evaluation-only** while its visual grammar is tuned: a first-class citizen of the registry with `production: false`, so it runs in the evaluation harness, is regression-tested, and can be promoted by flipping one flag once its quality gates pass. The new architecture exists partly to make that tuning cheaper.

Notably, it is the system that proves the architecture is not podcast-shaped: it wants **hard cuts** where podcast wants fades, and a **high** placement-switch budget where podcast wants a low one. Both must be expressible without either one being a special case.

### 9.4 Coverage beyond podcast

This is a general caption system. The registry is the extensibility mechanism, and new content types are new DesignSystems, not new branches in `pipeline.py`.

| system | content | distinguishing evidence consumed |
|---|---|---|
| `GENERIC_SAFE_V1` | anything, fallback | occupancy, contrast |
| `PODCAST_EDITORIAL_V1` | interview, talking head, dialogue | active speaker, turn structure, affect |
| `CINEMATIC_KINETIC_EDITORIAL` | narrative, montage, brand film | shot rhythm, camera motion, colour |
| `SOCIAL_ENERGETIC_V1` | short-form social, reaction, vlog | arousal, beat grid, high switch budget |
| `PRODUCT_EXPLAINER_V1` | demo, tutorial, technical | product regions, burned-text avoidance, numeric emphasis |
| `MUSIC_DRIVEN_V1` | music-led edits, lyric-adjacent | `AudioSceneTrack` beat grid, tempo-snapped reveals |
| `SPORTS_V1` | highlights, commentary | high-motion occupancy, scoreboard as burned graphic |

`AudioSceneTrack`'s beat grid is what lets caption reveals snap to tempo in music-driven content — a genuinely differentiating capability that falls out of the evidence/identity split for free, and is impossible in the current architecture because there is nowhere to put the evidence.

## 10. Layout resolution

```python
TargetProfile
  width: int
  height: int
  fps: Fraction                    # source cadence by default; never silently forced to 30
  aspect_intent: str               # "source" | "9:16" | "1:1" | "16:9"
  crop_strategy: str               # "none" | "subject_tracked" | "center"
  delivery_safe_areas: DeliverySafeAreaProfile
  min_font_px: int
  max_lines: int
```

### 10.1 DeliverySafeAreaProfile is not occupancy

**Platform UI safe zones are target constraints, not source evidence.** They are not discovered in the video; they are asserted about where the video will be shown.

```python
DeliverySafeAreaProfile
  platform: str                    # none | reels | tiktok | shorts | youtube | broadcast
  orientation: str
  reserved: tuple[RectF, ...]      # normalized to the TARGET frame
  rationale: str
```

Keeping these separate matters concretely: the same source, delivered to YouTube 16:9 and to Reels 9:16, has **identical** OccupancyTrack and **different** DeliverySafeAreaProfile. Merging them would force re-analysis per target and would make the analysis cache wrong.

The layout resolver combines source occupancy (mapped through the crop transform) with delivery safe areas when resolving geometry. LayoutQA checks both.

### 10.2 Resolver responsibilities

1. Map placement intent to candidate regions using `ActiveSpeakerTrack`, `PersonTrack`, `FaceTrack` and negative-space analysis, transformed into target coordinates through the crop.
2. Measure real text with real font metrics at the target size — including the variable-font instance actually being used.
3. Wrap, fit and balance lines within the candidate region and the DesignSystem's `max_lines`.
4. If the block does not fit: re-layout (rewrap, bounded size step), then try the next legal intent. **Never clamp a coordinate flat and let text hit the border**, which is the current `max(margin_x, ...)` bug.
5. Apply the stability-scope hold.
6. Emit exact geometry plus the resolved `ContrastPlan`.

```python
LayoutPlan
  schema_version: str
  creative_plan_id: str
  creative_plan_schema_version: str
  target: TargetProfile
  captions: tuple[LayoutCaption, ...]    # exact rects, lines, glyph runs, timing
  provenance: {design_system, version, analysis_cache_key, resolver_version}
```

## 11. Rendering

The renderer is a **deterministic executor**. It receives a LayoutPlan and produces frames. It makes no creative decisions, and specifically it does not decide contrast, casing, tracking or transition behaviour.

### 11.1 Primitive priority

1. **Tracking / letter spacing.** Cheapest, highest expressive return, and required by the affect grammar. Must be **font and style aware**: connected scripts including Allura receive no arbitrary positive tracking. The typography contract declares per-role tracking bounds and the renderer enforces them.
2. **Variable font weight.** `typography.py` already parses `variable_axes` and then explicitly ignores them, so this unlocks continuous 100–900 weight from fonts already shipped. **Cache instances by `(font_path, size, frozen_axis_values)` and never mutate a cached font object across unrelated words** — `set_variation_by_axes` mutates in place, and sharing one object across a run is a real and subtle corruption bug.
3. **Efficient frame streaming.** Replace PNG-per-state on disk plus concat demux with rasterization of only the changed overlay region streamed to ffmpeg. Also fixes the forced `max(30, fps)` cadence, which currently mangles 23.976 and 25 fps sources.
4. **Continuous easing.** Replace the 2–3 discrete step lists in `layout.py:_v3_word_states` with sampled animation curves.
5. **Additional bounded effects** — blur-in, gradient fill, masked wipe — added only when an actual DesignSystem requires them.

Rendering optimization must not couple to creative decision logic. The pipe layer knows about rects and frames, not about emotion.

## 12. QA architecture

QA is an architectural layer with three stages and its own artifacts, not a post-hoc script.

### 12.1 Hard safety invariants — universal, non-negotiable

These apply to every DesignSystem, every target, every render:

| invariant | check |
|---|---|
| frame containment | no ink outside the target frame |
| valid geometry | no NaN, no negative or zero dimensions, no inverted rects |
| high-confidence forbidden overlap | zero, across the full display interval |
| face/mouth/eye overlap where policy forbids it | zero |
| canonical timing integrity | no word exposed before canonical onset; no illegal caption overlap |
| renderer success | no dropped or corrupt frames; output duration matches source within tolerance |
| export validity | container, codec, dimensions, cadence and audio stream all as requested |

Violation is a **failure**, never a warning.

### 12.2 DesignSystem quality gates — per-system, declared in the system

| gate | why it is not universal |
|---|---|
| placement switch budget | podcast wants very low; kinetic cinematic intentionally recomposes often |
| accent density and min gap | identity-specific by definition |
| minimum caption duration | language and reading-speed dependent |
| characters per second | language dependent; CJK and Latin differ substantially |
| motion intensity ceiling | the whole point of differentiating systems |
| hold duration policy | genre dependent |
| centroid drift within stability scope | tighter for editorial, looser for kinetic |

A global "max 6 switches per minute" law would make `CINEMATIC_KINETIC_EDITORIAL` permanently non-compliant. Each system declares its own budgets, and QA evaluates against the active system's declaration.

### 12.3 Three stages

**PlanQA** — accent budget and gap compliance, semantic coverage (every canonical word appears exactly once across presentation phrases), no illegal typography role, timing integrity against canonical speech, speaker-association validity, no placement intent outside the system's legal set.

**LayoutQA** — containment, high-confidence forbidden overlap over the full interval, delivery safe areas, face/mouth/eye safety, minimum usable contrast plan with measured ratios, line count and fit, safe-inset compliance, stability-scope drift.

**RenderQA** — actual encoded dimensions and cadence, actual visual bounds of rendered ink, frame timing, export validity, and a sampled re-measurement of contrast and overlap on decoded output frames. This is where the §1.7 measurement harness lives.

### 12.4 Repair loop

At most **two** bounded deterministic repair attempts per caption, each recorded:

```
attempt 1: re-resolve with the violating region hard-excluded
attempt 2: next legal placement intent, or contrast mode escalation, or accent removal
still invalid → safe fallback (GENERIC_SAFE geometry + contrast)
               + degraded = true
               + explicit machine-readable reason
```

**Never silently produce a broken frame.** A degraded caption is visible in the QAReport, in diagnostics, and in the studio UI.

### 12.5 QAReport

```python
QAReport
  schema_version: str
  plan_id, layout_plan_id, design_system, design_system_version
  analysis_cache_key
  hard_invariants: {name: {passed, detail}}
  quality_gates:   {name: {measured, budget, passed}}
  per_caption: [{caption_id, degraded, reasons, repairs_attempted}]
  measurements: {accent_density, switch_count_per_min, median_drift_px_per_s,
                 min_contrast_ratio, p10_contrast_ratio, forbidden_overlap_frames,
                 cps_p95, min_duration_s}
```

Checked into the evidence trail for every release render. This converts founder review from taste into evidence: re-render the same clip and put the scorecard beside it.

## 13. Optional LLM / VLM Creative Director

```
AnalysisBundle → CreativeContext → LLM/VLM Director
                                        ↓
                        bounded recommendations only:
                          design_system_id + variant
                          treatment suggestions
                          accent candidate spans
                          editorial intent notes
                                        ↓
                        deterministic CreativePlanCompiler   ← authoritative
```

The model **may not** emit pixel coordinates, arbitrary font file paths, unregistered colours or raw renderer instructions. Every recommendation is validated against the active DesignSystem's legal vocabulary and discarded if it does not typecheck.

Model failure, timeout or unavailability falls back to a **fully shippable deterministic plan**. This inverts the current default, where `--ai-creative` is on, silently falls back after paying full latency, and depends on an Ollama install that is not in `requirements.txt`. Deterministic is the default; the model is an enhancement whose accepted/rejected/fallback counts are reported prominently.

This lands in Phase 7, only after deterministic planning, QA, replay and plan editing are mature. A model layered on an unstable base amplifies instability.

---

## Part III — Final specifications

## 14. Final source-tree structure

```
magic_hour/
  core/
    geometry.py            # RectF, transforms, crop mapping
    timing.py              # intervals, Fraction-based fps, tolerance helpers
    ids.py                 # stable id generation
    versioning.py          # schema version registry, canonical_json
    errors.py

  media/
    probe.py               # container metadata, true cadence
    demux.py               # 16 kHz audio, frame sampling
    encode.py              # ffmpeg invocation primitives
    pipe.py                # streamed rawvideo compositing

  speech/
    transcription.py
    alignment.py
    normalization.py       # display normalization, never mutates canonical text
    canonical_plan.py      # CanonicalSpeechPlan + provenance
    export.py              # SRT / VTT / ASS from canonical plan

  understanding/
    bundle.py              # AnalysisBundle assembly
    manifest.py            # AnalysisManifest, canonical key derivation
    cache.py               # content-addressed store, replay, inspect
    shots/detector.py
    people/tracker.py      # PersonTrack, FaceTrack
    speaker/
      provider.py          # ActiveSpeakerProvider protocol
      deterministic.py     # default evidence scorer
      light_asd.py         # optional MIT-licensed backend
      track.py             # ActiveSpeakerTrack, intervals, turn segmentation
    occupancy/
      track.py             # OccupancyTrack, OccupancyRegion, classes
      registry.py          # detector registration
      detectors/
        person.py  face.py  motion.py  clutter.py
        persistent_overlay.py          # shot-aware
        transient_card.py              # multi-signal
        burned_text.py                 # PaddleOCR detection stage / MSER fallback
    audio/
      prosody.py           # per-speaker baselines
      scene.py             # speech/music/silence/SFX, loudness, beat grid
    affect/
      provider.py          # AffectEvidenceProvider protocol
      dsp.py               # default, no licensing surface
      lexicon.py           # optional, licence-gated
      discourse.py         # DiscourseState
    visual/
      camera_motion.py
      color.py
      content_profile.py

  creative/
    context.py             # CreativeContext assembly
    design/
      tokens.py
      system.py            # DesignSystem schema
      registry.py          # DesignSystemRegistry
      systems/
        generic_safe_v1.py
        podcast_editorial_v1.py
        cinematic_kinetic_editorial.py     # production: false
        social_energetic_v1.py
        ...
    phrasing/planner.py    # PresentationPhrasePlan
    treatment/
      modifiers.py         # TreatmentModifiers
      accent.py            # DP allocation
    placement/
      intents.py           # semantic vocabulary
      stability.py         # StabilityScope
      planner.py           # intent selection, interval-union legality
    resolver.py            # CreativeResolver
    compiler.py            # CreativePlanCompiler
    plan.py                # CreativePlan schema + provenance

  layout/
    target.py              # TargetProfile
    safe_areas.py          # DeliverySafeAreaProfile
    measurement.py         # font metrics, variable-instance aware
    line_breaking.py
    resolver.py            # intent → geometry
    plan.py                # LayoutPlan schema

  render/
    typography.py          # font registry, instance cache keyed by (path,size,axes)
    raster.py              # layer stack, ContrastPlan execution
    motion.py              # curve sampling, transition execution
    compositor.py
    export.py

  qa/
    invariants.py          # hard safety
    gates.py               # DesignSystem quality gates
    plan_qa.py  layout_qa.py  render_qa.py
    repair.py
    metrics.py             # the §1.7 measurement harness, productionized
    report.py              # QAReport

  director/                # Phase 7
    context_serializer.py
    provider.py
    validator.py

  api/
    pipeline.py            # facade
    jobs.py
    config.py              # one resolved-config contract for CLI, web, notebook

  compat/                  # migration only, deleted at end of Phase 3
    legacy_style_adapter.py
    legacy_placement_adapter.py
    legacy_models.py

src/                       # legacy package, shrinking, removed at end of Phase 3
assets/
  fonts/ models/ lexicons/ design_systems/
evaluation/                # harness, fixtures, baselines, reports
```

## 15. Final data-flow diagram

```
  ┌────────┐
  │ SOURCE │
  └───┬────┘
      │
      ├──────────────► media.probe ──► TargetProfile defaults (true cadence)
      │
      ▼
 ┌────────────────────────────┐
 │ speech/                    │──► CanonicalSpeechPlan ──────────┐  (IMMUTABLE)
 │  transcribe → align        │                                  │
 └────────────────────────────┘                                  │
      │                                                          │
      ▼                                                          │
 ┌─────────────────────────────────────────────────┐             │
 │ understanding/                                  │             │
 │   shots ─┐                                      │             │
 │   people ├─► speaker ──┐                        │             │
 │   occupancy/detectors ─┼─► OccupancyTrack       │             │
 │   audio (prosody,scene)┤                        │             │
 │   affect + discourse ──┤                        │             │
 │   visual (motion,color)┘                        │             │
 │              keyed by AnalysisManifest          │             │
 └─────────────────┬───────────────────────────────┘             │
                   │                                             │
                   ▼                    ┌────────────────────────┘
          ┌──────────────────┐          │
          │ CreativeContext  │◄─────────┘
          └────────┬─────────┘
                   │
                   ▼
   ┌───────────────────────────────────┐      ┌──────────────────────┐
   │ DesignSystemRegistry              │─────►│ DesignSystem@version │
   │  user > project > auto > GENERIC  │      └──────────┬───────────┘
   └───────────────────────────────────┘                 │
                   │                                     │
                   ▼                                     ▼
          ┌─────────────────────────────────────────────────────┐
          │ CreativeResolver                                    │
          │  phrasing → modifiers → accent DP → intent+stability │
          │ CreativePlanCompiler (deterministic, authoritative)  │
          └───────────────────────┬─────────────────────────────┘
                                  │
                                  ▼
                        ┌──────────────────┐
                        │  CreativePlan    │──► PlanQA ──► repair(≤2)
                        │  + provenance    │
                        └────────┬─────────┘
                                 │
         ┌───────────────────────┼───────────────────────┐
         ▼                       ▼                       ▼
   TargetProfile           TargetProfile           TargetProfile
   (16:9 YouTube)          (9:16 Reels)            (1:1 Feed)
         │                       │                       │
         ▼                       ▼                       ▼
   ┌───────────┐           ┌───────────┐           ┌───────────┐
   │LayoutPlan │           │LayoutPlan │           │LayoutPlan │
   └─────┬─────┘           └─────┬─────┘           └─────┬─────┘
         │  LayoutQA ──► repair(≤2)                      │
         ▼                                               ▼
   ┌──────────────────────────────────────────────────────────┐
   │ render/  (deterministic executor)                        │
   └──────────────────────┬───────────────────────────────────┘
                          ▼
                RenderQA ──► OUTPUT + QAReport + provenance
```

## 16. Ownership table

| Layer | Owns | May read | May **never** do |
|---|---|---|---|
| `media/` | container I/O, cadence truth, encode primitives | source | interpret content |
| `speech/` | canonical transcript, word timing, semantic spans | audio | apply styling; be mutated by creative |
| `understanding/` | all evidence tracks, AnalysisManifest, cache | media, canonical speech | make styling or placement decisions |
| `creative/design/` | visual identity, legal vocabulary, quality budgets | nothing at runtime (authored data) | read raw pixels or model output directly |
| `creative/` (resolver) | presentation phrasing, modifiers, accent allocation, placement **intent**, CreativePlan | CreativeContext, DesignSystem | emit pixel coordinates; mutate canonical speech; invent identity outside the DesignSystem |
| `layout/` | intent → exact geometry, measurement, fit, ContrastPlan resolution, LayoutPlan | CreativePlan, TargetProfile, font metrics, occupancy, safe areas | change creative intent; choose fonts or accents |
| `qa/` | invariants, gates, repair orchestration, QAReport | everything | alter creative intent outside the declared bounded repairs |
| `render/` | rasterization, motion execution, compositing, encode | LayoutPlan | decide contrast, casing, tracking or transitions |
| `director/` | bounded recommendations | CreativeContext | emit geometry, fonts, colours or renderer instructions |
| `api/` | one resolved-config contract, job orchestration | all | embed creative logic |

## 17. Migration order

Vertical slices, each independently testable, each with a compatibility boundary. No big-bang rewrite, and no permanent parallel systems.

### Phase 0 — Immediate visual safety *(1–2 weeks)*
Ship the founder-visible fixes inside the current runtime, behind the new contracts where cheap.

- `OccupancyTrack` + `PersistentOverlayDetector` (shot-aware) + `TransientCardDetector` + `BurnedTextDetector`
- Interval-union exclusion with confidence tiers, wired into existing placement
- `ContrastPlan` computed in the creative layer, consumed by `renderer.py`, replacing the hardcoded halo
- `magic-hour setup` model fetcher so YuNet face safety actually runs
- Seed `qa/metrics.py` from the §1.7 harness

The existing production path stays intact. This is additive.

### Phase 1 — Core plan architecture *(2–3 weeks)*
`AnalysisBundle`, `AnalysisManifest`, content-addressed cache, `CreativeContext`, `CreativePlan`, `LayoutPlan`, schema versioning, provenance. Compatibility adapters in `compat/` translate existing runtime objects both ways so nothing breaks. No style family is rewritten yet.

### Phase 2 — Podcast as the first full vertical slice *(3–4 weeks)*
`ActiveSpeakerTrack` (deterministic scorer), placement intents, stability scope, `PODCAST_EDITORIAL_V1` with Montserrat SemiBold + rationed Allura, occupancy-aware placement, target `LayoutPlan`, full three-stage QA. Proof that the architecture works end to end. **No 60-second rule.**

### Phase 3 — Consolidate creative authority *(3–4 weeks)*
Migrate the ten style modules behind `DesignSystemRegistry` / `CreativeResolver` / `CreativePlanCompiler`, **one family at a time**, each with frozen fixtures and visual comparison. Remove each obsolete authority immediately after its parity is documented. `compat/` and `src/` are deleted at the end of this phase. This is the phase that must not be allowed to stall, because a half-migrated style layer is worse than either endpoint.

### Phase 4 — Affect and discourse *(2–3 weeks)*
`AffectState`, `DiscourseState`, speaker-relative prosody baselines, `TreatmentModifiers`, DP accent allocation, `PresentationPhrasePlan`, bounded emotional timing. Podcast is the first validation case. The lexicon provider interface ships; no encumbered lexicon ships.

### Phase 5 — Renderer expression *(2–3 weeks)*
Font-aware tracking, safely cached variable-weight instances, streamed frame rendering with true source cadence, continuous curves. Added only as actual DesignSystems require them.

### Phase 6 — Studio, preview, plan editing *(3–4 weeks)*
Because `CreativePlan` is the artifact: edit accent, change placement intent, switch DesignSystem, change typography, change platform target — none of which re-transcribes or re-analyses. Preview reuses the cached `AnalysisBundle`.

### Phase 7 — Optional model Creative Director *(open)*
Only after deterministic planning, QA, replay and editing are mature.

### Migration safety protocol — applied before every phase

1. Freeze representative production fixtures (this Smriti Mandhana clip, a non-30 fps clip, a no-audio clip, a single-shot locked-off clip, a multi-shot kinetic clip, a portrait social clip)
2. Record current output evidence and QA measurements
3. Add contract tests for the boundary being moved
4. Migrate **one ownership boundary**
5. Run full regression
6. Compare visual output frame-wise
7. Remove the old authority only after parity or intentional change is documented

## 18. Module disposition

| Current module | Disposition | Notes |
|---|---|---|
| `src/_0_media/ffmpeg.py` | **migrate** → `media/` | keep cadence parsing; remove the 30 fps floor |
| `src/_2_speech/transcription.py`, `alignment.py` | **migrate** → `speech/` | becomes canonical plan producer |
| `src/_2_speech/transcript_normalizer.py` | **migrate** → `speech/normalization.py` | display-only, never mutates canonical |
| `src/_2_speech/prosody.py` | **migrate** → `understanding/audio/prosody.py` | add per-speaker baselines |
| `src/_2_speech/caption_chunker.py`, `caption_chunker_v2.py` | **migrate** → `creative/phrasing/` | becomes presentation phrasing; canonical chunking stays in speech |
| `src/_2_speech/pause_analyzer.py` | **migrate** → `understanding/audio/` | currently unreachable; it has value in phrasing |
| `src/_1_understanding/vision.py` | **split** → `understanding/people/`, `occupancy/detectors/` | one sampling pass, many detectors |
| `src/_1_understanding/content_profile.py`, `semantic_genre.py`, `visual_genre.py` | **migrate** → `understanding/visual/` | feeds automatic DesignSystem selection |
| `src/_1_understanding/classification_evaluation.py` | **move** → `evaluation/` | currently unreachable from production |
| `src/_3_creative/style/style_profiles.py`, `presets.py`, `style_library.py`, `caption_style_presets.py`, `template_registry.py` | **become data** → `creative/design/systems/*`, `tokens.py` | their content survives as authored tokens |
| `src/_3_creative/style/style_selector.py`, `style_resolver.py`, `creative_style.py`, `styles.py` | **deprecate → remove** | behaviour absorbed by `CreativeResolver` |
| `src/_3_creative/style/podcast_short_form.py` | **remove** | encodes the 60-second rule, which is deleted |
| `src/_3_creative/semantics/creative_profile.py` (`EMOTIONAL_WORDS`) | **remove** | replaced by affect/discourse providers |
| `src/_3_creative/semantics/phrase_prominence.py` | **migrate** → `creative/treatment/` | prominence is a real input to accent scoring |
| `src/_3_creative/motion/creative_motion.py` | **promote** → `creative/design/` motion grammar | currently dead code with usable concepts |
| `src/_3_creative/placement/placement.py`, `placement_policy.py` | **migrate** → `creative/placement/` + `layout/resolver.py` | split intent from geometry |
| `src/_3_creative/placement/podcast_placement.py` | **split → remove** | speaker logic to `understanding/speaker/`; intents to `creative/placement/`; geometry to `layout/` |
| `src/_3_creative/placement/occlusion_policy.py` | **migrate** → `layout/` | becomes a layout strategy, gated by DesignSystem |
| `src/_3_creative/planning/caption_treatment_director.py` | **deprecate → remove** | superseded by `CreativeResolver` |
| `src/_3_creative/planning/creative_planning/*` | **migrate** → `director/` | contracts survive; defaults inverted to off |
| `src/_4_layout/layout.py` (2,022 lines) | **split** → `layout/measurement.py`, `line_breaking.py`, `resolver.py`; state generation → `render/motion.py` | highest-risk module; characterization tests first |
| `src/_4_layout/text_measurement.py`, `line_breaking.py` | **migrate** → `layout/` | currently unreachable; the new resolver needs them |
| `src/_5_render/renderer.py` | **migrate** → `render/raster.py` | layer stack; consumes `ContrastPlan` |
| `src/_5_render/compositor.py` | **migrate** → `render/compositor.py` + `media/pipe.py` | remove PNG-per-state and the fps floor |
| `src/_5_render/export.py` | **migrate** → `render/export.py` + `qa/render_qa.py` | validation becomes RenderQA |
| `src/core/models.py` (661 lines) | **split** | types follow their owning layer |
| `src/cli.py`, `web/server.py` | **migrate** → `api/` | one resolved-config contract; defaults unified |
| 8 root shims (`src/vision.py`, `src/caption_chunker.py`, …) | **remove** in Phase 1 | pure `sys.modules` indirection |
| `scripts/creative_planner{,_v2,_v3}.py`, `edit_compiler{,_v2}.py` | **archive** → `evaluation/_archive/` | parallel generations of superseded experiments |
| `tests/` (61 modules) | **migrate incrementally** | each becomes a contract test for its new owner |

## 19. Versioned artifact schemas

Every artifact carries `schema_version` plus a provenance block. A saved plan states exactly which schema, which DesignSystem version and which analysis provenance produced it.

| Artifact | Version key | Provenance contents |
|---|---|---|
| `CanonicalSpeechPlan` | `speech_plan.v1` | asr model/revision/config, alignment version, language |
| `AnalysisManifest` | `analysis_manifest.v1` | every detector id, version, weight hash, threshold set |
| `AnalysisBundle` | `analysis_bundle.v1` | manifest, cache key, per-track schema versions, produced-at |
| `CreativeContext` | `creative_context.v1` | analysis cache key, context builder version (versioned only when serialized) |
| `DesignSystem` | `design_system.v1` + per-system `version` | system id, version, author, production flag |
| `CreativePlan` | `creative_plan.v1` | speech plan id, analysis cache key, design system id+version, resolver version, compiler version, per-decision provenance |
| `LayoutPlan` | `layout_plan.v1` | creative plan id + schema, target profile, resolver version, font metric snapshot |
| `QAReport` | `qa_report.v1` | plan ids, design system version, invariant and gate results, measurements, repairs |

**Replay contract:** given a source file, an `AnalysisBundle` (or its cache key), a `CreativePlan` and a `TargetProfile`, the render must be byte-identical modulo encoder non-determinism. Any deviation is a bug. Schema migrations are explicit, versioned, and tested with fixtures of the old schema.

## 20. Production and evaluation boundaries

| | Production | Evaluation |
|---|---|---|
| Location | `magic_hour/` | `evaluation/` |
| DesignSystems | `production: true` only | all, including `CINEMATIC_KINETIC_EDITORIAL` |
| Degraded stages | flagged in QAReport; `--strict` fails | allowed and recorded |
| Model backends | off by default | freely enabled |
| Detectors | registered, versioned, hashed | experimental detectors allowed |
| Fixtures | frozen, committed manifests | free |
| Gate | all hard invariants + active system gates | measured, not enforced |

Rules: production code never imports from `evaluation/`. An experimental DesignSystem or detector is promoted to production by satisfying its declared gates on the frozen fixture set, not by existing. A `production: false` system still runs in CI regression so it never rots.

## 21. Risks and mitigations

| # | Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|---|
| 1 | **Phase 3 stalls**, leaving old and new style authorities coexisting permanently | high | high | Phase 3 is scoped per family with a deletion step inside each family's definition of done. `compat/` carries an expiry test that fails CI after Phase 3's target date. Do not start Phase 4 with `compat/` non-empty. |
| 2 | Occupancy detectors produce false positives, over-constraining placement and pushing everything to bottom-center | medium | high | Confidence tiers with only the high tier hard-excluding; temporal-support requirement; QA reports how often the hard tier fired and how often `BOTTOM_CENTER_SAFE` was the fallback. Watch that number as a regression signal. |
| 3 | Active speaker misattribution on reaction shots and off-screen speakers | medium | medium | Ambiguity preserves prior same-shot state rather than guessing; `person_track_id = None` is a legal outcome; `placement_confidence` separately gates whether speaker-relative intents are attempted at all. |
| 4 | Lexicon or SER licensing contaminates the commercial product | medium | **severe** | Verified: NRC-VAD is non-commercial-only; audEERING dimensional SER is CC BY-NC-SA. Ship neither by default. Provider interface with a DSP default that has no licensing surface. `THIRD_PARTY_NOTICES` generated from the manifest. Legal review before any provider is enabled in production. |
| 5 | `layout.py` split (2,022 lines) regresses geometry subtly | medium | high | Characterization tests captured from current output *before* touching it; frame-wise visual comparison on frozen fixtures; split along proven seams only. |
| 6 | Analysis cache serves stale evidence after a silent detector change | medium | high | Manifest includes weight hashes and threshold sets, not just versions. A CI test asserts that changing any detector threshold changes the cache key. |
| 7 | Streamed rendering introduces cadence or A/V sync drift | medium | high | RenderQA asserts encoded cadence equals `TargetProfile.fps` exactly and output duration matches source within tolerance, on every render. |
| 8 | Accent budget tuned to one clip does not generalize | high | medium | Budget is a DesignSystem parameter, percentile-threshold self-calibrating per video, and validated across the full frozen fixture set, not one clip. |
| 9 | DesignSystem proliferation fragments quality | medium | medium | Every system must pass `GENERIC_SAFE`'s hard invariants and declare its own gates; systems without a maintained fixture set are demoted to `production: false`. |
| 10 | Per-target LayoutPlans multiply render cost | low | medium | Analysis and CreativePlan are shared; only layout and render repeat. Measure and publish per-target marginal cost. |
| 11 | Provenance and QA artifacts bloat storage | low | low | Retention policy: full provenance for release renders, sampled for preview renders. |
| 12 | Long videos exceed memory despite bounded planner state | medium | medium | Streaming/chunked analysis with an explicit peak-memory budget; a 90-minute fixture in CI with a memory-ceiling assertion. Do not claim O(1) upstream. |

## 22. Acceptance criteria per phase

**Phase 0**
- `forbidden_overlap_frames = 0` on the Smriti Mandhana fixture, specifically at t = 14.0, 14.25, 38.25, 40.5
- Both persistent overlays (disclosure card, sponsor bug) and the transient subscribe card detected with correct `t_start` / `t_end`
- A single-shot locked-off fixture produces **zero** high-confidence persistent-overlay regions (no false wall detection)
- `min_contrast_ratio >= 4.5` body on all fixtures; the 14 s caption escalates to a non-black-halo mode
- YuNet loads from `assets/models/`; `--strict` fails when absent
- Full existing test suite green

**Phase 1**
- Identical render output before and after contract introduction on all frozen fixtures (byte-identical modulo encoder)
- Changing DesignSystem, typography or target does **not** invalidate the analysis cache; changing any detector threshold **does**
- `CreativePlan` and `LayoutPlan` round-trip through serialization and replay to identical renders
- `analysis inspect` dumps every track

**Phase 2**
- Mid-sentence jump at 39–41 s eliminated: `median_drift_px_per_s <= 8 @720p` within a stability scope
- Zero side flips within a single speaker turn
- `min_inset >= 0.05` on all fixtures; zero flat-clamped coordinates
- Speaker turn changes inside a continuous two-person shot **do** move the caption (stability scope is not shot-only)
- The same `CreativePlan` renders correct 16:9 and 9:16 `LayoutPlan`s
- No duration-based branch anywhere in the creative or placement path

**Phase 3**
- `compat/` and `src/` deleted
- Exactly one authority writes each visual parameter, asserted by a static check in CI
- Visual parity documented per migrated family, or the difference explicitly signed off

**Phase 4**
- `accent_density` in `[0.20, 0.25]` on the podcast fixtures, no two consecutive accented captions, one span per caption
- Accent DP is order-independent: shuffling candidate evaluation order yields identical selection
- The `I was 13, / 14, / 15` orphan split no longer occurs
- Zero canonical timing violations from emotional timing adjustment
- No encumbered lexicon or model in the default install

**Phase 5**
- Allura receives zero positive tracking; connected glyphs verified visually
- Variable-weight instances correctly cached; a test asserts no cross-word font-object mutation
- Output cadence equals source cadence on a 23.976 fps fixture
- Render wall-clock measurably reduced versus PNG-per-state on a 60 s fixture

**Phase 6**
- Changing accent, placement intent, DesignSystem or target in the studio triggers **zero** re-transcription and zero re-analysis
- Preview render available within a defined time budget on a cached bundle

**Phase 7**
- Model unavailable, timing out or emitting invalid output yields a fully shippable deterministic plan with zero visual degradation versus deterministic-only
- Zero model-emitted geometry, font paths or unregistered colours reach the compiler

## 23. Exact recommended next implementation task

**Build `understanding/occupancy/` as a standalone, independently testable vertical slice, and wire only its exclusion rule into the existing placement path.**

Concretely, in order:

1. Create `understanding/occupancy/track.py` with `OccupancyRegion`, `OccupancyClass`, `OccupancyTrack` and the `active(t0, t1, min_cls)` query. Contract only, no detectors.
2. Create `understanding/occupancy/registry.py` and the `OccupancyDetector` protocol.
3. Implement `detectors/transient_card.py` with the five-signal conjunction from §5.4. This is the detector that fixes the founder's exact complaint.
4. Implement `detectors/persistent_overlay.py` with the shot-aware confidence ladder from §5.3, consuming existing `FrameAnalysis.scene_cut` until `ShotTrack` exists.
5. Add a single function `candidate_is_legal(rect, caption_interval, occupancy_track)` implementing interval-union exclusion with confidence tiers (§7.4), and call it as a **filter before scoring** in `placement.py` and `podcast_placement.py`. Do not restructure either file yet.
6. Add `qa/metrics.py:forbidden_overlap_frames` from the §1.7 harness and assert zero on the Smriti Mandhana fixture.

**Why this task first.** It is the smallest change that makes the founder-visible defect impossible; it introduces a contract that every later phase depends on (`OccupancyTrack` is consumed by placement, layout, QA and eventually the model director); it is fully testable in isolation with synthetic fixtures before touching real video; and it requires no change to the creative or render layers. It proves the detector-behind-a-contract pattern on the highest-value case before that pattern is applied ten more times.

Estimated: 3–5 days including tests and the synthetic fixture set.

Do **not** start with the style-module consolidation. That is Phase 3 for a reason: it is the highest-risk, lowest-visibility change in the plan, and it should happen after the contracts it will migrate into have been proven by two shipped vertical slices.
