# Production Creative Caption System — Implementation Plan


> [!WARNING]
> **SUPERSEDED / HISTORICAL PLAN (15 September 2026)**  
> This implementation plan documented an earlier 8-layer proposal and interim development milestone.  
> **Canonical Target Architecture:** See [docs/CREATIVE_ENGINE_ARCHITECTURE.md](CREATIVE_ENGINE_ARCHITECTURE.md).  
> **Current Subsystem Contract:** See [docs/SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md).

**Status:** Superseded / Historical Reference
**Date:** 15 September 2026
**Scope:** Evolve the current local-first V3 pipeline into a production-accepted, profile-driven caption system.
**Primary decision:** Models understand and rank bounded choices; deterministic code owns the final visual result.

---

## 1. Executive decision

Magic Hour should not continue toward a free-form LLM that designs every caption independently. That path is slow, visually inconsistent, difficult to reproduce, and difficult to evaluate. The current Creative V2 contextual planner remains useful as an experiment and as a safe fallback source of suggestions, but it should not become the product's primary creative authority.

The production architecture will be:

```text
multimodal evidence
    -> structured content/style profile
    -> curated template-family resolver
    -> constrained palette ranking
    -> semantic moment plan
    -> deterministic creative-plan compiler
    -> geometric and perceptual validation
    -> preview and optional correction
    -> deterministic render
```

The product promise becomes:

> Understand the video, select an appropriate visual language, and execute it consistently with minimal manual work.

This is deliberately narrower than “AI creates the design.” It is also more defensible: outputs are reproducible, explainable, testable, editable, and safe.

---

## 2. Current foundation and migration boundary

### Implementation progress — 15 September 2026

- Implemented the first production migration slice in `understanding/content_profile.py`:
  multi-axis format, tone, pace, speaker mode, visual density/character,
  edit energy, camera mode, confidence, evidence, and degraded-state contracts.
- Integrated the profile into pipeline diagnostics and the contextual planning
  direction payload.
- Implemented deterministic profile-to-template selection in
  `template_registry.py`, reusing renderer-backed V3 presets and preserving
  manual override precedence.
- Replaced the web Creative V2 binding with profile-driven classification and
  deterministic template execution; the legacy free-form contextual planner is
  no longer invoked by that engine choice.
- Implemented bounded profile-to-palette selection in `palette_registry.py`.
  Automatic profiles may select only registered primary/accent/glow roles, and
  manual preset colors remain authoritative.
- Split the former single genre decision into independently routed axes:
  accepted transcript evidence owns semantic format/category and template;
  accepted visual evidence owns presentation/camera mode and placement behavior;
  tone plus measured visual character own the registered palette. Podcast
  treatment now requires a compatible semantic/presentation profile, so an
  interview-looking educational lesson keeps educational typography.
- Added a six-video labelled development manifest under
  `benchmarks/production_profiles/` and a reproducible per-axis evaluator in
  `scripts/evaluate_production_profiles.py`. The current development result is
  6/6 semantic format, 6/6 category, 5/6 presentation, 6/6 visual character,
  and 6/6 tone after transcript review. This is tuning data, not a holdout or a
  production accuracy claim.
- Replaced fine-grained visual genre routing with eight category-level CLIP
  choices backed by multiple observable prompts. On the current local manifest,
  visual category accuracy is 23/31; the result is useful for routing but is not
  yet a production acceptance claim because no sealed holdout exists.
- Podcast speaker mode remains explicitly degraded/unknown until diarization is
  implemented (0/6 on the labelled speaker axis by design). A dedicated visual
  presentation classifier is also required to replace the remaining ambiguous
  talking-head abstention. Measured per-scene contrast scoring and learned
  candidate ranking remain the next palette slice.
- Added the first `speech/` layer with word-level prominence scoring. It scores
  every word from relative energy, pitch, duration, onset, pauses, semantic
  role, and phrase position; excludes filler words; selects at most one word per
  caption; and caps selected captions at 45%. Creative Director consumes the
  selected word while style policies remain responsible for its visual form.
  A real Asus pass selected 9/32 caption moments. The weights are development
  defaults and still require a labelled prominence benchmark.

The repository already contains most of the required primitives:

| Existing capability | Current owner | Production use in the new system |
| --- | --- | --- |
| Media probing and audio extraction | `pipeline.py`, `ffmpeg.py` | Reuse unchanged behind an ingest stage |
| ASR and word timestamps | `speech/transcription.py`, `speech/alignment.py` | Produce the canonical timed-word artifact |
| Phrase-aware chunking | `caption_chunker_v2.py`, `caption_analysis.py` | Remain the deterministic caption segmentation baseline |
| Transcript classification | `understanding/content_classification.py`, `understanding/semantic_genre.py` | Become one signal in a multi-label profile |
| Visual classification | `understanding/visual_genre.py`, `vision.py` | Supply format, density, subject, and scene evidence |
| Style families and presets | `style_profiles.py`, `caption_style_presets.py`, `style_library.py` | Become the initial template registry |
| Semantic and creative roles | `semantic_rules.py`, `creative_intent.py`, `creative_director.py` | Produce bounded moment roles, not pixels |
| Prosody | `prosody.py`, `audio_tone.py` | Supply emphasis and energy evidence |
| Podcast planning | `podcast_short_form.py`, `podcast_placement.py` | First production profile implementation |
| Geometry and placement | `layout.py`, `placement.py` | Remain authoritative for dimensions and anchors |
| Subject protection | `vision.py`, `occlusion.py` | Remain an optional safety layer after base placement |
| Rendering | `renderer.py`, `compositor.py` | Remain the only production pixel path |
| Contextual AI planning | `creative_planning/` | Restrict to bounded ranking/advice and keep as fallback/experiment |
| Diagnostics and benchmarks | tests, `scripts/`, `benchmarks/` | Expand into an acceptance and release system |

### Migration rule

Do not create a parallel subtitle renderer or a second caption timeline. New profile, template, palette, and semantic decisions must compile into the existing `CaptionPlan`, `PlacementPlan`, `ResolvedCaptionLine`, `SubtitleState`, and V3 renderer contracts.

### Existing safety invariants that remain mandatory

1. Production candidate generation excludes all top/upper anchors.
2. One continuously visible caption block owns one base anchor and X/Y for its full segment.
3. Word animation may change opacity, scale, glow, or reveal, but not base placement.
4. Captions remain spatially stable across cuts during speech.
5. Silent post-speech hold may be trimmed at a cut.
6. A failed creative or vision decision retains a readable deterministic caption.
7. Comparison tooling invokes the production pipeline; it does not implement a separate renderer.

---

## 3. Goals, non-goals, and assumptions

### 3.1 Functional goals

- Detect a video's format, tone, pace, speaker structure, visual density, and editing energy.
- Resolve one stable global style family with controlled segment-level variants.
- Select a visually compatible palette from validated options.
- Create readable, well-timed captions with bounded semantic emphasis.
- Support podcast/interview speaker separation as the first complete profile.
- Generate a fast representative preview before the full render.
- Allow profile, template, palette, and transcript correction without repeating expensive analysis.
- Preserve a deterministic baseline whenever a model or optional dependency is unavailable.
- Emit versioned artifacts explaining every material decision.

### 3.2 Non-functional goals

| Dimension | Initial target | Release requirement |
| --- | --- | --- |
| Reproducibility | Same plan + renderer version produces the same states | Required |
| Caption coverage | 100% of accepted timed speech appears in states | Required |
| Unsafe geometry | 0 clipped or out-of-safe-region caption states | Required |
| Position stability | 0 base-position changes within a visible segment | Required |
| Degraded execution | Explicitly reported by stage and reason | Required |
| Preview reuse | Style changes do not repeat ASR/vision | Required |
| Cancellation | Stops work and never publishes a partial final output | Required |
| Accessibility | Contrast/readability policy is machine-checked | Required |
| Offline baseline | Full deterministic render works without an LLM | Required |
| Observability | Stage timings, model versions, fallbacks, and validation results are persisted | Required |

Latency targets must be established from the benchmark machines rather than invented. The first milestone records p50/p95 stage timing for short portrait clips on CPU-only and available-GPU configurations.

### 3.3 Non-goals for the first production release

- Generating arbitrary fonts, animations, gradients, or hex colours from prose.
- Learning a style directly from copyrighted reference videos.
- Automatically re-editing the source video.
- Cloud multi-tenant scaling before the local product is accepted.
- Supporting every content category at launch.
- Claiming engagement improvement without controlled user or publishing data.

### 3.4 Planning assumptions

- Local-first Python remains the primary runtime.
- The current Pillow/FFmpeg V3 renderer remains the production renderer.
- Optional models may use GPU, but CPU-safe fallback remains mandatory.
- One engineer can implement the plan incrementally; phases are ordered to produce useful releases.
- User overrides always outrank automatic classification.

---

## 4. End-to-end flow

```mermaid
flowchart TD
    A[Upload video] --> B[Ingest and media validation]
    B --> C[Extract canonical audio and metadata]
    C --> D1[ASR + word alignment]
    C --> D2[VAD + prosody + music features]
    B --> D3[Scene sampling + cuts + motion]
    B --> D4[Faces + people + OCR + occupancy]
    D1 --> E[Evidence bundle]
    D2 --> E
    D3 --> E
    D4 --> E
    E --> F[Content/style profiler]
    F --> G{Profile confidence sufficient?}
    G -- No --> H[Conservative profile or user choice]
    G -- Yes --> I[Template-family resolver]
    H --> I
    E --> J[Palette candidate generator]
    I --> K[Constrained palette ranker]
    J --> K
    D1 --> L[Caption chunking + semantic moments]
    D2 --> L
    I --> M[Creative-plan compiler]
    K --> M
    L --> M
    D4 --> M
    M --> N[Static plan validation]
    N --> O{Valid?}
    O -- No --> P[Fallback ladder]
    P --> N
    O -- Yes --> Q[Representative preview render]
    Q --> R{User accepts or auto-accept policy passes?}
    R -- Adjust --> S[Profile/template/palette/transcript override]
    S --> M
    R -- Accept --> T[Final deterministic render]
    T --> U[Encoded-output validation]
    U --> V[Publish MP4 + SRT + manifest]
```

### 4.1 Runtime sequence

```mermaid
sequenceDiagram
    actor User
    participant Web as Web/CLI
    participant Job as Job orchestrator
    participant Analysis as Analysis pipeline
    participant Profile as Profile resolver
    participant Plan as Creative compiler
    participant Validate as Validator
    participant Render as V3 renderer

    User->>Web: Submit video and optional overrides
    Web->>Job: Create job
    Job->>Analysis: Build or load evidence bundle
    Analysis-->>Job: analysis.json + transcript.json
    Job->>Profile: Resolve profile and candidate templates
    Profile-->>Job: profile.json + palette candidates
    Job->>Plan: Compile immutable creative plan
    Plan->>Validate: Validate full timeline
    Validate-->>Plan: Pass or bounded fallback requests
    Plan-->>Job: creative_plan.json + validation.json
    Job->>Render: Render representative preview windows
    Render-->>Web: Preview frames/video + decisions
    User->>Web: Accept or override
    Web->>Job: Recompile only affected planning stages
    Job->>Render: Transactional final render
    Render-->>Job: Staged MP4
    Job->>Validate: Probe encoded output
    Validate-->>Web: Final MP4, SRT, manifest
```

---

## 5. Stage design

## 5.1 Stage A — ingest and preflight

### Responsibilities

- Validate that the upload is a supported, decodable media file.
- Probe streams, duration, frame rate, dimensions, rotation, audio presence, and codecs.
- Calculate a stable source fingerprint.
- Reject impossible or unsafe jobs before model loading.
- Create a job workspace with explicit retention policy.

### Output: `SourceManifest`

```json
{
  "schema_version": 1,
  "source_fingerprint": "sha256:...",
  "duration_seconds": 37.6,
  "width": 720,
  "height": 1280,
  "fps": 30.0,
  "rotation": 0,
  "has_audio": true,
  "video_stream_index": 0,
  "audio_stream_index": 1
}
```

### Implementation

- Extend existing media probing instead of adding another decoder.
- Make output writing transactional: render beside the destination, validate it, then atomically promote it.
- Reject files outside job/upload roots in the web layer.
- Add explicit limits for upload size, duration, and concurrent jobs.

### Acceptance tests

- Valid MP4/MOV/WebM paths.
- Rotation metadata.
- Variable frame rate.
- No-audio media.
- Multiple audio/video streams.
- Corrupt/truncated media.
- Cancellation leaves no published partial MP4.

## 5.2 Stage B — canonical multimodal evidence

Analysis runs once per source fingerprint and analysis-config version.

### Audio and transcript evidence

- ASR words, punctuation, language, confidence, and source timing.
- Optional forced alignment for supported languages.
- Voice activity and silence intervals.
- Speaker turns and overlapping-speech intervals.
- Pitch, intensity, speaking rate, and local energy.
- Music/speech ratio and major audio events when available.

WhisperX is useful reference architecture because it combines voice activity detection and forced phoneme alignment to improve word timestamps; it should inform evaluation before replacing existing transcription components. Speaker diarization can use a local adapter such as `pyannote.audio`, but it must remain optional because model availability, runtime, licensing/access, and CPU cost require explicit evaluation.

### Visual evidence

- Deterministic representative timestamps.
- Scene cuts and shot boundaries.
- Face/person tracks with confidence and temporal identity.
- Foreground/subject occupancy maps.
- OCR regions and detected text confidence.
- Brightness, contrast, saturation, and dominant-colour statistics.
- Motion and edit density.
- Platform UI exclusion zones.

### Evidence contract

```python
@dataclass(frozen=True)
class EvidenceBundle:
    schema_version: int
    source_fingerprint: str
    words: tuple[TimedWord, ...]
    speaker_turns: tuple[SpeakerTurn, ...]
    audio_windows: tuple[AudioWindow, ...]
    scene_windows: tuple[SceneWindow, ...]
    subject_tracks: tuple[SubjectTrack, ...]
    protected_regions: tuple[TimedRegion, ...]
    ocr_regions: tuple[TimedRegion, ...]
    visual_samples: tuple[VisualSample, ...]
    model_manifest: ModelManifest
    degraded_stages: tuple[DegradedStage, ...]
```

### Caching key

```text
source fingerprint
+ analysis schema version
+ ASR/alignment model identity
+ vision configuration
+ diarization model identity
```

Do not include style or palette options in this key. A style change must not rerun analysis.

## 5.3 Stage C — content/style profiling

### Why genre is insufficient

`podcast` describes format, but it does not describe whether the clip is serious, comedic, fast, emotional, single-speaker, split-screen, face-heavy, or visually sparse. Classification must therefore be multi-axis.

### Profile contract

```python
class ContentFormat(Enum):
    PODCAST_INTERVIEW = "podcast-interview"
    TALKING_HEAD = "talking-head"
    EDUCATIONAL_TUTORIAL = "educational-tutorial"
    PRODUCT_DEMO = "product-demo"
    STORY_VLOG = "story-vlog"
    HIGH_ENERGY_ENTERTAINMENT = "high-energy-entertainment"
    CINEMATIC_EMOTIONAL = "cinematic-emotional"
    UNKNOWN = "unknown"

@dataclass(frozen=True)
class ContentStyleProfile:
    schema_version: int
    primary_format: ContentFormat
    secondary_formats: tuple[ScoredLabel, ...]
    tones: tuple[ScoredLabel, ...]
    pace: Literal["slow", "medium", "fast"]
    speaker_mode: Literal["none", "solo", "alternating", "overlap", "unknown"]
    visual_density: Literal["sparse", "balanced", "dense"]
    edit_energy: Literal["low", "medium", "high"]
    camera_mode: Literal["static", "talking-head", "screen", "mixed", "dynamic"]
    language: str
    confidence: float
    evidence: tuple[DecisionEvidence, ...]
    degraded: bool
```

### Resolution algorithm

1. Compute deterministic audio, transcript, and visual features.
2. Obtain independent format predictions per modality.
3. Fuse scores using calibrated weights learned from the evaluation manifest.
4. Resolve the remaining axes independently.
5. Apply contradiction checks, such as “alternating speakers” with one detected speaker.
6. If confidence is below threshold, select `UNKNOWN`/conservative profile or request user selection.
7. Persist all candidate scores and evidence.

### LLM role

An LLM may classify transcript-level intent or adjudicate ambiguous profile candidates, but it receives a bounded enum schema and evidence summary. It does not select fonts, coordinates, or animations here.

### User precedence

```text
explicit user profile
  > explicit template
  > automatic profile
  > conservative default
```

## 5.4 Stage D — template-family registry

### Template structure

Templates are curated data backed by renderer-supported capabilities:

```python
@dataclass(frozen=True)
class CreativeTemplate:
    id: str
    version: int
    compatible_formats: tuple[ContentFormat, ...]
    font_profile: str
    composition: str
    placement_policy: str
    palette_family_ids: tuple[str, ...]
    timing_policy: TimingPolicy
    semantic_policy: SemanticPolicy
    motion_policy: MotionPolicy
    speaker_policy: SpeakerPolicy
    fallback_template_id: str | None
```

### Initial template families

| Profile | Initial variants | Primary behavior |
| --- | --- | --- |
| Podcast/interview | Clean, editorial, assertive | Speaker consistency and restrained motion |
| Talking-head education | Clean focus, keyword-led, list mode | Clarity and key-term emphasis |
| Product demo | Premium tech, feature-led, minimal | Protect product/UI and emphasize specifications |
| Story/vlog | Casual, editorial story, warm | Emotion-aware but stable |
| High-energy entertainment | Social punch, sport/hype | Faster reveals and stronger bounded emphasis |
| Cinematic/emotional | Minimal serif, soft editorial | Low churn and intentional whitespace |

Only podcast ships in the first profile release. Other families enter production only after their own reference set and acceptance rubric pass.

### Template authoring rules

- Use bundled and registered fonts only.
- Specify semantic colour roles, not raw per-caption colours.
- Specify bounded ranges for scale and animation.
- Define a conservative fallback.
- Include supported aspect ratios and languages.
- Carry a version number; never silently alter prior rendered plans.
- Validate every template against synthetic worst-case strings and real reference clips.

## 5.5 Stage E — palette art direction

### Decision

The model ranks approved palette candidates. It never invents an unchecked palette.

### Candidate generation

1. Sample stable frames across beginning, middle, and end.
2. Mask faces/skin when extracting candidate accents where practical.
3. Extract dominant background and salient accent colours.
4. Add profile-specific curated palettes.
5. Generate light/dark text variants with outline or backing treatment.
6. Reject candidates that fail contrast or speaker-separation constraints.
7. Present the remaining candidates to the ranker.

### Palette contract

```python
@dataclass(frozen=True)
class PalettePlan:
    palette_id: str
    primary_text: str
    emphasis_text: str
    outline: str
    backing: str | None
    speaker_roles: tuple[tuple[str, str], ...]
    source: Literal["curated", "visual-derived", "fallback"]
    ranker_confidence: float | None
    validation_summary: PaletteValidation
```

### Ranking input

- Profile and tone labels.
- Candidate palette IDs and semantic descriptions.
- Representative frame thumbnails or extracted colour statistics.
- Brand colour override, if explicitly provided.
- Required speaker-role count.

### Ranking output

```json
{
  "palette_id": "podcast-warm-03",
  "speaker_role_mapping": {
    "speaker-0": "primary",
    "speaker-1": "accent"
  },
  "confidence": 0.82,
  "reason_codes": ["warm-set", "dark-background", "two-speaker-separation"]
}
```

### Validation

- Contrast against sampled pixels behind the actual proposed text region.
- Minimum role separation for multiple speakers.
- Legibility must not depend on hue alone.
- Stable palette across the entire video.
- Maximum one primary and one emphasis colour in the first release.
- Low confidence resolves to the template's default palette.

## 5.6 Stage F — caption segmentation and semantic moments

### Deterministic segmentation owns

- Word coverage.
- Phrase boundaries.
- Line count and width.
- Minimum and maximum display duration.
- Pause-aware transitions.
- Scene-cut timing policy.
- Speaker-turn boundaries.

### Semantic planner owns

- `SUPPORT`, `EMPHASIS`, or `HERO` role.
- Zero to three contiguous emphasis words.
- Hook, claim, contrast, list item, number, or payoff tags.
- Confidence and evidence.

### Semantic contract

```python
@dataclass(frozen=True)
class SemanticMoment:
    caption_id: int
    role: Literal["SUPPORT", "EMPHASIS", "HERO"]
    emphasis_span: tuple[int, ...]
    tags: tuple[str, ...]
    confidence: float
    evidence: tuple[str, ...]
    source: Literal["rules", "model", "fallback"]
```

### Constraints

- At least 70% of captions should normally remain `SUPPORT`; tune from benchmark evidence.
- Consecutive `HERO` treatments are prohibited by default.
- A model omission produces deterministic `SUPPORT`, never missing captions.
- Model results cannot change transcript text or timing.
- Numbers and proper nouns may receive deterministic emphasis without an LLM.

## 5.7 Stage G — deterministic creative-plan compiler

The compiler joins evidence, profile, template, palette, captions, semantic moments, and user overrides into one immutable plan.

```mermaid
flowchart LR
    P[ContentStyleProfile] --> C[CreativePlanCompiler]
    T[CreativeTemplate] --> C
    PA[PalettePlan] --> C
    CAP[Caption plans] --> C
    S[Semantic moments] --> C
    V[Protected regions] --> C
    U[User overrides] --> C
    C --> CP[CreativePlan]
```

### Plan contract

```python
@dataclass(frozen=True)
class CreativePlan:
    schema_version: int
    plan_id: str
    source_fingerprint: str
    analysis_version: str
    renderer_version: str
    profile: ContentStyleProfile
    template_id: str
    template_version: int
    palette: PalettePlan
    captions: tuple[CreativeCaption, ...]
    degraded_stages: tuple[DegradedStage, ...]
```

Each `CreativeCaption` contains only renderer-supported, validated values:

- Caption/timed-word identity.
- Semantic role and emphasis span.
- Resolved one/two-line word ranges.
- Registered body and emphasis font keys.
- Semantic colours resolved from `PalettePlan`.
- Bounded scales.
- Base safe anchor.
- Motion preset ID.
- Speaker role.
- Decision sources.

The compiler must be pure: no model calls, file decoding, or rendering.

## 5.8 Stage H — validation and fallback ladder

Validation has three levels.

### Static contract validation

- Schema and enum validity.
- Complete, ordered word coverage.
- Registered font and glyph support.
- Allowed scale and motion ranges.
- No production top/upper anchor.
- Valid speaker-role mapping.

### Measured timeline validation

- Geometry for every caption state.
- Final ink bounding box within safe margins.
- No base movement within a visible segment.
- Scene-cut speech continuity.
- OCR/person/foreground overlap thresholds.
- Reading speed and minimum exposure.
- Actual pixel contrast on representative frames.
- Animation does not create transient clipping.

### Encoded-output validation

- FFprobe can read final video and audio streams.
- Expected duration tolerance.
- Expected dimensions and rotation.
- Nonempty rendered frames during caption intervals.
- SRT/manifest paths correspond to the promoted MP4.

### Per-caption fallback ladder

```text
requested creative treatment
    -> fit within same treatment
    -> simpler variant of same template
    -> template base/support treatment
    -> production V3 baseline
```

### Per-stage fallback ladder

```text
diarization unavailable -> anonymous speaker turns -> neutral podcast treatment
vision unavailable      -> fixed bottom-safe geometry -> no occlusion effect
palette ranker fails     -> template default palette
semantic model fails     -> deterministic semantic rules
profile confidence low   -> conservative profile or user choice
preview fails            -> preserve prior accepted plan and report failure
final render fails       -> preserve prior output; never promote partial media
```

Strict benchmark/release mode must fail acceptance when a required stage degrades, even if the user-facing runtime can fall back successfully.

## 5.9 Stage I — preview and correction

### Preview selection

Select three to five windows that cover:

- Opening hook.
- A typical support caption.
- A semantic emphasis moment.
- Each detected speaker where possible.
- The densest or most visually risky scene.
- A scene cut during or near speech.

Render a low-resolution preview or contact sheet from the same production plan and renderer.

### User controls

- Confirm/change detected profile.
- Choose among up to three compatible templates.
- Choose among validated palettes.
- Edit transcript text and speaker labels.
- Reduce animation intensity.
- Revert a caption or full video to the safe baseline.

Changing profile, template, palette, or animation recompiles the plan but reuses evidence. Transcript edits invalidate only affected caption segmentation, semantics, and downstream plan sections.

### Product rule

Do not present a raw confidence number as certainty. Show “High confidence,” “Needs review,” or the two most plausible profile options, while preserving numeric diagnostics for developers.

## 5.10 Stage J — rendering, jobs, and artifacts

### Job state machine

```text
QUEUED
  -> INGESTING
  -> ANALYZING_AUDIO
  -> ANALYZING_VIDEO
  -> PROFILING
  -> PLANNING
  -> VALIDATING
  -> PREVIEW_READY
  -> RENDERING
  -> VERIFYING
  -> COMPLETE

Any active state -> CANCELLING -> CANCELLED
Any active state -> FAILED
```

### Artifact layout

```text
job-<id>/
  source/
    source.mp4
  analysis/
    source_manifest.json
    transcript.json
    evidence.json
    model_manifest.json
  planning/
    profile.json
    palette_candidates.json
    creative_plan.json
    validation.json
  preview/
    preview.mp4
    contact-sheet.jpg
  output/
    final.staging.mp4
    final.mp4
    final.srt
    render_manifest.json
```

Generated job artifacts remain ignored unless intentionally promoted as benchmark fixtures.

### Idempotency

- Every stage records its input fingerprint and schema/version.
- Re-running a completed stage with identical inputs reuses its artifact.
- A changed template invalidates planning and rendering only.
- A changed transcript invalidates caption planning onward.
- A changed source invalidates everything.

---

## 6. First production profile: podcast/interview

Podcast is the best first profile because its creative rules are clear and measurable.

## 6.1 Profile variants

### `podcast-clean`

- High-readability sans typography.
- Stable bottom-safe placement.
- Colour or compact label separates speakers.
- Mostly support captions.
- No entrance movement of the base block.

### `podcast-editorial`

- Restrained body/accent font pairing.
- Warm or neutral curated palettes.
- Hero treatment limited to hooks and conclusions.
- Same speaker and placement rules as clean.

### `podcast-assertive`

- Stronger weight and emphasis scale.
- Suitable for debate/business/motivational excerpts.
- Still bounded to one stable base placement.

## 6.2 Speaker strategy

1. Obtain diarized speaker turns when available.
2. Track visible speakers independently from voices.
3. Correlate active speech with mouth/face activity only when confidence is sufficient.
4. Never assume `speaker-0` is always the left visible person.
5. Persist anonymous identities such as `speaker-0`, `speaker-1` unless the user names them.
6. Assign each speaker one stable colour role for the complete video.
7. At low confidence, use neutral captions rather than incorrect person-specific placement.
8. Treat overlapping speech as a defined layout state, not as two independently moving captions.

## 6.3 Short vs long form

- Reuse the repository's implemented duration-based podcast format decision initially.
- Short portrait clips use stable bottom-safe editorial compositions.
- Long-form interviews may use speaker-adjacent placement only when person tracks are stable and all safety checks pass.
- Both paths compile through the same plan and renderer.

## 6.4 Podcast acceptance set

Minimum reference coverage:

- Solo static camera.
- Two-person split frame.
- Alternating close-ups.
- Rapid speaker turns.
- Overlapping speech.
- Background music.
- Low-light footage.
- Existing lower thirds.
- Multiple scene cuts.
- More than 60 seconds.
- Portrait, square, and landscape inputs.
- Model-unavailable offline fallback.

---

## 7. Evaluation and production acceptance

Unit tests prove contracts; they do not prove creative quality. Production acceptance needs a versioned real-media benchmark and blinded human review.

## 7.1 Dataset structure

Create `benchmarks/production_profiles/manifest.json` with licensed or internally permitted media only.

Each item records:

- Profile labels and secondary attributes.
- Expected speaker count/mode.
- Transcript reference where permitted.
- Known protected regions or risky scenes.
- Reference template family.
- Review permissions and provenance.
- Duration/aspect/language/noise tags.

Split into:

- Development set for tuning.
- Frozen acceptance set.
- Adversarial edge-case set.

Never tune thresholds against the frozen acceptance set.

## 7.2 Automated metrics

| Layer | Metric |
| --- | --- |
| ASR | Word error rate and missing-speech rate |
| Alignment | Median/p95 word-boundary error |
| Diarization | Diarization error rate and overlap handling |
| Classification | Macro F1, confusion matrix, calibration error, abstention accuracy |
| Captions | Speech coverage, words per caption, characters per second, micro-caption rate |
| Semantics | Emphasis precision/recall on labelled moments, hero frequency |
| Geometry | Safe-region violations, clipping, OCR/subject overlap |
| Stability | Base-position changes per visible segment |
| Palette | Contrast-failure rate, speaker-role collisions |
| Rendering | Encode success, A/V duration delta, frame-state coverage |
| Performance | Cold/warm p50 and p95 time per stage, peak RAM/VRAM |
| Reliability | Fallback rate by reason, cancellation correctness, cache hit rate |

Netflix's timed-text guidance is useful as a timing reference: caption timing should sit comfortably within the edit, and dialogue crossing a shot change must be treated differently from captions whose speech has ended. Reading speed should be measured per caption event rather than guessed globally.

## 7.3 Human review rubric

Reviewers score each output from 1–5 for:

- Transcript correctness.
- Timing naturalness.
- Readability.
- Visual-theme fit.
- Profile appropriateness.
- Emphasis usefulness.
- Motion restraint.
- Speaker clarity.
- Visual consistency.
- Overall publishability without edits.

The key product metric is:

```text
publishable_without_visual_edits_rate
```

Also record:

```text
median_seconds_of_manual_correction_per_video
```

An output can be attractive and still fail production acceptance if it requires unpredictable correction.

## 7.4 Blind comparison

For every milestone, compare:

- Current deterministic V3 baseline.
- Current Creative V2 output.
- New profile/template system.
- A manually edited reference where rights permit.

Randomize labels and presentation order. Record reviewer preference and reason codes. Do not claim “Instagram quality” from internal familiarity with which system produced the output.

## 7.5 Initial release gates

Exact visual preference thresholds should be set after the first baseline, but these gates are non-negotiable:

- 100% timed-word coverage or explicit transcript rejection.
- Zero unsafe geometry in the automated acceptance set.
- Zero within-segment base-position changes.
- Zero silent stage degradation in strict mode.
- Deterministic replay from a saved plan.
- Cancelled/failed renders never overwrite a prior valid output.
- All published templates pass renderer and glyph tests.
- Every production profile beats or ties deterministic V3 on publishability and manual-correction time.

---

## 8. Observability and diagnostics

Every job should emit a structured stage record:

```json
{
  "stage": "palette-ranking",
  "status": "fallback",
  "started_at": "...",
  "elapsed_ms": 842,
  "input_fingerprint": "...",
  "implementation": "local-llm",
  "model": "...",
  "fallback_reason": "invalid_schema",
  "output_artifact": "planning/profile.json"
}
```

Required dashboards/reports for local development:

- Stage time distribution.
- Model cold/warm loading time.
- Fallback counts by stage and reason.
- Caption rejection/adjustment counts.
- Profile confusion matrix.
- Template and palette selection frequency.
- Safe-region and occupancy rejection frequency.
- Cache hit/miss rate.
- Peak memory.

Logs must never include full private transcripts by default. Persist transcript content only inside the job workspace with the same retention policy as the upload.

---

## 9. API and UI integration

The first implementation can remain local and reuse the existing web server. The contracts should nevertheless be explicit.

### Suggested endpoints

```text
POST   /api/jobs                         create upload/render job
GET    /api/jobs/{job_id}                status and stage diagnostics
POST   /api/jobs/{job_id}/cancel         request cancellation
GET    /api/jobs/{job_id}/analysis       profile and evidence summary
GET    /api/jobs/{job_id}/preview        preview artifact and plan summary
PATCH  /api/jobs/{job_id}/creative-plan  profile/template/palette overrides
PATCH  /api/jobs/{job_id}/transcript     transcript/speaker corrections
POST   /api/jobs/{job_id}/render         accept plan and render final output
GET    /api/jobs/{job_id}/output         final verified artifact metadata
```

### UI flow

```text
Upload
  -> analysis progress
  -> detected profile + confidence state
  -> three representative previews
  -> transcript/speaker warnings
  -> template and palette controls
  -> accept
  -> final render progress
  -> output + diagnostics summary
```

The default experience stays simple. Developer diagnostics remain collapsible rather than competing with the preview.

---

## 10. Implementation phases

Phases are dependency-ordered. Calendar estimates are intentionally omitted until owner count, hardware, and benchmark duration are measured.

## Phase 0 — freeze evidence and establish the baseline

### Work

- Freeze the current V3 and Creative V2 outputs on representative clips.
- Record commit, resolved config, model availability, runtime, and fallbacks.
- Create the initial podcast development and acceptance manifests.
- Add a strict benchmark mode that treats unexpected degradation as failure.
- Label current visual problems by taxonomy: transcription, timing, segmentation, profile, palette, emphasis, placement, animation, or render.

### Deliverables

- `benchmarks/production_profiles/manifest.json`
- Baseline MP4s and ignored local review artifacts.
- Reviewed baseline report.
- Machine-readable acceptance runner output.

### Exit gate

At least ten diverse podcast clips have reproducible baseline outputs and completed human rubrics.

## Phase 1 — versioned artifacts and transactional execution

### Work

- Introduce schema-versioned source, evidence, profile, creative-plan, validation, and render manifests.
- Add source/config fingerprints and stage reuse.
- Render to a staging path and atomically promote only after validation.
- Make cancellation and terminal job state truthful.
- Add retention and cleanup policy for uploads/jobs.

### Likely files

- Extend `models.py` only for genuinely shared product contracts.
- Add focused modules such as `analysis_artifacts.py` and `creative_plan.py`.
- Update `pipeline.py`, `compositor.py`, and `web/server.py`.

### Exit gate

A saved creative plan replays without model calls, and forced failures never replace a valid prior output.

## Phase 2 — canonical evidence bundle

### Work

- Consolidate existing transcript, prosody, scene, person, and occupancy output behind one immutable evidence contract.
- Add OCR region adapter.
- Add optional speaker-diarization adapter with explicit unavailable state.
- Record every model/config identity.
- Cache by source and analysis version.

### Likely files

- Reuse `speech/transcription.py`, `speech/alignment.py`, `speech/prosody.py`, and `vision.py`.
- Add `evidence.py`, `speaker_diarization.py`, and `ocr_regions.py` only if the contracts cannot live coherently in existing owners.

### Exit gate

Repeated style runs reuse analysis; missing optional models produce explicit degraded evidence without breaking the baseline.

## Phase 3 — multi-axis content/style profile

### Work

- Extend current genre/category results into the `ContentStyleProfile` contract.
- Preserve existing `ContentCategory` mapping for compatibility.
- Add format, tone, pace, speaker mode, visual density, edit energy, and camera mode.
- Calibrate confidence and abstention thresholds on the development set.
- Add manual profile override to CLI and web UI.

### Likely files

- Extend `understanding/content_classification.py`, `understanding/semantic_genre.py`, `understanding/visual_genre.py`, and `classification_evaluation.py`.
- Replace or evolve `creative_profile.py`; do not maintain two competing profile types.

### Exit gate

The profiler beats the current category classifier on the labelled development set and correctly abstains on ambiguous inputs.

## Phase 4 — template registry and palette director

### Work

- Convert existing V3 presets/style profiles into versioned templates.
- Add template compatibility checks.
- Implement deterministic palette candidate generation.
- Implement contrast and speaker-role validation.
- Restrict the LLM/VLM to candidate ranking with schema validation and cache.
- Add profile-default palette fallback.

### Likely files

- Evolve `caption_style_presets.py`, `style_profiles.py`, `style_library.py`.
- Add `palette_planning.py` and `template_registry.py` only where existing modules cannot own the behavior clearly.
- Reuse `creative_planning/provider.py` for bounded local-model access.

### Exit gate

Every template/palette combination passes synthetic contrast, glyph, scale, and geometry tests; model failure produces the template default.

## Phase 5 — deterministic semantic compiler

### Work

- Normalize current semantic output into `SemanticMoment`.
- Enforce role frequency and adjacency rules.
- Compile profile + template + palette + moments into `CreativePlan`.
- Remove per-caption model control over raw layout choices in the production path.
- Preserve Creative V2 behind an experimental flag and as diagnostic comparison.

### Likely files

- Reuse `semantic_rules.py`, `creative_intent.py`, `creative_director.py`.
- Evolve `creative_planning/contracts.py` toward the final plan schema without breaking saved-plan replay.
- Keep `rendering.py` as the bridge to existing layout/render contracts.

### Exit gate

The same evidence and user options produce byte-stable plan JSON and equivalent rendered state geometry.

## Phase 6 — podcast production profile

### Work

- Implement the three podcast templates.
- Add stable speaker colour roles.
- Integrate diarized turns with caption ownership.
- Implement low-confidence neutral fallback.
- Define overlapping-speech layout.
- Validate short/long-form behavior and speaker-adjacent placement.

### Likely files

- Evolve `podcast_short_form.py`, `podcast_placement.py`, `caption_style_presets.py`.
- Add speaker identity to the plan contract rather than the renderer.

### Exit gate

Podcast profile passes automated safety gates and wins blind publishability/manual-correction comparison against both current baselines.

## Phase 7 — preview and correction UX

### Work

- Add representative preview selection and low-resolution render.
- Add profile/template/palette selection.
- Add transcript and speaker-label correction.
- Implement dependency-aware invalidation so analysis is reused.
- Make progress, cancellation, fallback, and failure states visible.

### Likely files

- `web/server.py`, `web/app.js`, `web/index.html`, `web/app.css`.
- Keep business rules in Python modules, not JavaScript.

### Exit gate

A user can correct profile, palette, speaker, or transcript and regenerate preview without rerunning unrelated analysis.

## Phase 8 — additional profiles

Implement in this order after podcast acceptance:

1. Talking-head educational.
2. Product demonstration.
3. Story/vlog.
4. High-energy entertainment.
5. Cinematic/emotional.

Each profile requires its own references, template variants, adversarial cases, benchmark metrics, and human acceptance gate. Do not ship all profiles simultaneously based on code coverage alone.

---

## 11. Test strategy

### Unit tests

- Schema parsing and serialization.
- Fingerprint stability.
- Profile fusion and abstention.
- Template compatibility.
- Palette candidate and contrast rules.
- Semantic role bounds.
- Deterministic compiler snapshots.
- Fallback selection.
- Cache invalidation.

### Property/invariant tests

- Every source word appears exactly once in the caption timeline.
- No generated production anchor is top/upper.
- Plan parsing never produces unregistered fonts.
- Any invalid creative variant resolves to a valid fallback.
- A caption's base X/Y is constant throughout its segment.
- Renderer states cannot exceed frame-safe bounds.

### Integration tests

- Model success, malformed response, omission, timeout, and unavailable states.
- Profile override precedence.
- Analysis cache reuse after style changes.
- Transcript edit invalidation.
- Preview and final render use the same plan.
- Cancellation and transactional output promotion.

### Encoded smoke tests

- Portrait, square, and landscape.
- VFR and rotated media.
- Silence and no-audio input.
- Unicode and missing-glyph fallback.
- Rapid cuts and long single utterance.
- Two speakers and overlapping speech.

### Real-media review

Automated test success is necessary but not sufficient. Every renderer, timing, template, palette, or placement change must run the affected real-media acceptance subset.

---

## 12. Key architectural decisions and trade-offs

| Decision | Benefit | Cost/trade-off |
| --- | --- | --- |
| Multi-axis profile instead of single genre | Better template fit and clearer evidence | More labels and evaluation work |
| Curated templates instead of free-form design | Consistency, safety, reproducibility | Requires strong human template design |
| Model ranks palettes instead of generating colours | Bounded creativity and reliable fallback | Less novelty |
| One immutable creative plan | Replay, caching, debugging, editing | Requires schema/version discipline |
| Podcast-first rollout | Clear rules and measurable acceptance | Other content remains on baseline longer |
| Existing V3 renderer remains authoritative | Minimal regression risk | Some future effects require extending V3 carefully |
| Optional local diarization | Better speaker separation without mandatory network | Runtime/model footprint and imperfect identity mapping |
| Strict benchmark mode | Prevents hidden degraded “passes” | More benchmark failures to investigate |
| Human publishability metric | Measures real product usefulness | Review cost and subjectivity |

---

## 13. Risks and mitigations

| Risk | Impact | Mitigation |
| --- | --- | --- |
| Profile labels are too broad | Wrong style selection | Multi-axis schema, calibrated abstention, user override |
| LLM output remains inconsistent | Plan churn or invalid choices | Enum schemas, candidate ranking, caching, deterministic fallback |
| Palette matches theme but fails readability | Unusable captions | Pixel-level contrast plus outline/backing validation |
| Diarization assigns the wrong speaker | Misleading visual identity | Confidence threshold, anonymous roles, neutral fallback, user correction |
| Visual sampling misses a difficult scene | Later overlap/clipping | Risk-window selection and full-timeline geometry checks |
| Too many hero moments | Visual fatigue | Frequency/adjacency rules and human benchmark rubric |
| Preview differs from final render | Loss of trust | Same plan, renderer, fonts, and layout; preview changes only resolution/window |
| Model/runtime cost becomes unacceptable | Slow local experience | Analysis cache, batched stages, bounded calls, explicit stage profiling |
| Existing modules duplicate new contracts | Maintenance burden | Evolve existing owners; deprecate rather than parallelize contracts |
| Unit tests create false confidence | Visually poor release | Frozen real-media set and blind human acceptance |
| Uploaded media is retained indefinitely | Privacy/storage risk | Explicit retention, cleanup, and per-job workspace policy |

---

## 14. Definition of production accepted

The system is production accepted for a profile only when:

1. Its profile taxonomy and templates are versioned and documented.
2. The frozen real-media acceptance set represents realistic and adverse inputs.
3. Automated timing, coverage, stability, geometry, contrast, and encoding gates pass.
4. Model-unavailable and low-confidence paths produce a valid baseline.
5. Preview and final output are produced from the same saved plan.
6. The user can correct transcript, profile, template, palette, and speaker labels.
7. Blind review shows lower or equal manual-correction time than the deterministic baseline.
8. The majority of reviewed outputs are publishable without visual edits at the agreed threshold.
9. Stage performance and fallback rates meet measured release budgets.
10. Failures/cancellation never overwrite a valid output or hide degraded execution.

“Looks good on one clip” is not production acceptance.

---

## 15. Immediate next actions

1. Freeze a ten-clip podcast benchmark and review the current V3 and Creative V2 outputs.
2. Define the first `ContentStyleProfile`, `CreativeTemplate`, `PalettePlan`, and `CreativePlan` schemas.
3. Add strict benchmark-mode degradation reporting.
4. Make final artifact publication transactional.
5. Convert existing podcast presets into three versioned templates.
6. Implement deterministic palette candidates and validation before adding any model ranker.
7. Add optional bounded palette ranking with a profile-default fallback.
8. Build the podcast plan compiler and speaker-role mapping.
9. Add representative preview and correction controls.
10. Run blind comparison and only then promote podcast to production.

---

## 16. References

### Repository references

- [`SYSTEM_ARCHITECTURE.md`](SYSTEM_ARCHITECTURE.md) — current runtime, invariants, and ownership boundaries.
- [`AUTO_STYLE_ARCHITECTURE.md`](AUTO_STYLE_ARCHITECTURE.md) — implemented classification, category, typography, and placement architecture.
- [`CREATIVE_PLAN_V2.md`](CREATIVE_PLAN_V2.md) — contextual planning contracts and experiment history.
- [`creative-planning/README.md`](creative-planning/README.md) — current bounded local planning subsystem.
- [`podcast-placement-v1.md`](podcast-placement-v1.md) — podcast placement behavior and evaluation history.
- [`../CODEBASE_AUDIT.md`](../CODEBASE_AUDIT.md) — current evidence, drift, risk, and release-readiness audit.

### Research and industry references

- Bain et al., [WhisperX: Time-Accurate Speech Transcription of Long-Form Audio](https://arxiv.org/abs/2303.00747) — VAD, batched transcription, forced alignment, and word-level timing reference.
- Bredin et al., [pyannote.audio: neural building blocks for speaker diarization](https://arxiv.org/abs/1911.01255) — voice activity, speaker change, overlap, and diarization reference.
- Radford et al., [Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020) — zero-shot visual-text classification reference; use only with task-specific evaluation and calibrated fallback.
- Tzelepis et al., [Automatic movie genre classification and emotion recognition via a BiProjection Multimodal Transformer](https://www.sciencedirect.com/science/article/pii/S1566253524004196) — evidence that audio, visual, and textual modalities can complement one another for genre/emotion classification. Movie classification is not directly equivalent to short-form content profiling, so this is architectural support rather than a production model recommendation.
- W3C WAI, [Making Audio and Video Media Accessible](https://www.w3.org/WAI/media/av/) — captions, transcripts, and accessible media workflow.
- W3C WAI, [Understanding minimum text contrast](https://www.w3.org/WAI/WCAG22/Understanding/contrast-minimum) — minimum contrast reference and rationale.
- W3C WAI, [Understanding captions](https://www.w3.org/WAI/WCAG22/Understanding/captions-live.html) — synchronization, speaker/non-speech information, and avoiding obstruction of relevant visuals.
- Netflix Partner Help, [Subtitle Timing Guidelines](https://partnerhelp.netflixstudios.com/hc/en-us/articles/360051554394-Timed-Text-Style-Guide-Subtitle-Timing-Guidelines) — scene-change and dialogue-timing reference.
- Netflix Partner Help, [How reading speed is measured](https://partnerhelp.netflixstudios.com/hc/en-us/articles/115001352212-How-is-reading-speed-measured-Do-punctuation-and-spaces-count) — per-event characters-per-second reference.
- Descript, [Video Caption Generator](https://www.descript.com/tools/video-caption-generator) — editable transcript, speaker labels, templates, and hard/soft caption workflow reference.
- CapCut, [Auto Caption workflow](https://www.capcut.com/help/how-to-recognise-subtitles) — automatic caption generation followed by manual timing/text/style correction.
- TikTok for Business, [Creative Codes](https://ads.tiktok.com/business/library/Creative_Codes_ENG.pdf) — platform UI safe-space and short-form creative reference.

---

## 17. Final recommendation

Treat the current system as a capable deterministic baseline plus an experimental contextual planner. The next product should not be “Creative V3” as another larger prompt. It should be a versioned creative operating system built from:

- multimodal evidence,
- a calibrated content/style profile,
- a small curated template registry,
- constrained palette art direction,
- bounded semantic moments,
- deterministic compilation and validation,
- fast preview and correction,
- and real-media acceptance evidence.

Build and prove podcast first. Expand only when each new profile demonstrates that it reduces manual editing while preserving safety and consistency.
