# AGENTS.md

## Purpose

This file defines repository-wide instructions for coding agents working in this project.

These rules are intentionally general.

Do not treat current experiments, temporary priorities, active milestones,
or future ideas as permanent architectural requirements unless they are
documented in the relevant task or design document.

When instructions conflict, follow this order:

1. Explicit user/task instructions
2. More specific nested `AGENTS.md`
3. Repository documentation
4. Existing code and tests
5. This root `AGENTS.md`

---

# 1. Scope

These instructions apply to the entire repository unless overridden by a
more specific `AGENTS.md` in a subdirectory.

Do not assume that an instruction about one subsystem applies to another.

Examples:

- rendering rules belong to rendering code
- caption rules belong to caption-processing code
- benchmark rules belong to benchmark tooling
- model rules belong to model/inference code

Respect module boundaries.

---

# 2. Understand Before Editing

Before making non-trivial changes:

1. inspect the relevant files
2. identify callers and dependencies
3. inspect relevant tests
4. understand existing behavior
5. determine whether the requested change is local or architectural

Do not modify code based only on filenames or assumptions.

Prefer understanding the current implementation before proposing a replacement.

---

# 3. Do Not Infer Unstated Requirements

Do not invent requirements from:

- old comments
- abandoned experiments
- previous implementation versions
- filenames
- TODOs without context
- benchmark artifacts
- speculative future architecture

Do not assume a future feature should be implemented unless the current task
explicitly requests it.

If a future system is documented, treat it as design context, not an automatic
implementation request.

---

# 4. Task Boundaries

Implement only what is required to complete the current task correctly.

Do not combine unrelated work such as:

- feature implementation + broad refactor
- bug fix + architecture redesign
- cleanup + dependency migration
- performance work + visual redesign

unless explicitly requested or strictly necessary.

When additional work is useful but not required, report it separately rather
than implementing it automatically.

---

# 5. Preserve Existing Behavior

Unless the task explicitly requests a behavior change, treat existing behavior
as the regression baseline.

Preserve where applicable:

- public APIs
- CLI behavior
- configuration formats
- serialized data
- output paths
- benchmark conventions
- rendering behavior
- caption timing
- placement behavior

Do not make compatibility-breaking changes casually.

If compatibility must be broken, document exactly:

- what changed
- why
- affected callers
- required migration

---

# 6. Refactoring

Refactor only when it provides a concrete benefit.

Good reasons include:

- removing real duplication
- clarifying responsibility
- reducing coupling
- fixing a correctness problem
- enabling the requested feature
- improving testability

Avoid speculative abstractions.

Do not create unused:

- factories
- registries
- protocols
- interfaces
- managers
- service layers
- wrapper classes
- packages

solely because they might be useful later.

Prefer small, coherent changes over large structural rewrites.

---

# 7. Architecture

Respect existing ownership boundaries.

A module should primarily own one domain responsibility.

Prefer dependency direction from:

data/models/utilities
    ->
domain logic
    ->
higher-level orchestration

Avoid circular dependencies.

Avoid having low-level components depend on high-level orchestration.

Examples of undesirable coupling:

- renderer importing pipeline
- utility code importing CLI
- domain logic depending on benchmark scripts
- tests becoming required runtime dependencies

Keep orchestration separate from implementation logic where practical.

---

# 8. Configuration

Prefer explicit configuration over hidden behavior.

Avoid:

- duplicated configuration values
- unexplained magic numbers
- environment-specific behavior without documentation
- mutable global configuration

Keep configuration close to the domain that owns it.

Do not create a giant generic constants module unless values are genuinely
shared across domains.

---

# 9. Data Models

Use typed data structures where they improve clarity.

Prefer:

- dataclasses
- enums
- typed dictionaries
- protocols where genuinely needed
- explicit function signatures

Avoid excessive object hierarchies.

Prefer composition over deep inheritance.

Do not introduce new models merely to rename existing dictionaries unless
there is a meaningful correctness or maintainability benefit.

---

# 10. Error Handling

Fail clearly.

Error messages should explain:

- what failed
- relevant input or context
- what the user/developer can do next

Do not silently swallow unexpected exceptions.

Use fallback behavior only when fallback is intentional and documented.

Avoid catching broad `Exception` unless re-raising with context or operating at
an appropriate application boundary.

---

# 11. Logging and Diagnostics

Keep debugging information useful and intentional.

Do not commit temporary:

- print statements
- debug dumps
- local file paths
- experimental logs
- profiling output

Prefer structured or existing logging mechanisms.

Diagnostics should not alter production behavior.

---

# 12. Performance

Do not optimize without evidence.

Preserve clear code unless profiling or task requirements justify complexity.

Pay attention to expensive operations such as:

- repeated video decoding
- repeated model loading
- unnecessary frame copies
- repeated font loading
- repeated serialization
- redundant subprocess execution

Reuse expensive resources when safe and appropriate.

Do not sacrifice correctness for micro-optimizations.

---

# 13. Dependencies

Do not add dependencies unnecessarily.

Before adding a package, determine whether:

- existing dependencies already provide the capability
- the standard library is sufficient
- the dependency introduces heavy runtime or deployment cost

Avoid adding heavyweight ML dependencies for small utility tasks.

When adding a dependency:

- use a maintained package
- update dependency files
- document why it is required

Do not change dependency versions unrelated to the task.

---

# 14. Tests

Production-code changes should be accompanied by appropriate validation.

Prefer:

- deterministic unit tests for pure logic
- integration tests for subsystem boundaries
- regression tests for behavior-sensitive output

Do not rewrite expected values merely to make tests pass.

When a test fails, determine whether it is:

- an actual regression
- a pre-existing failure
- a missing dependency
- a missing fixture
- platform/environment sensitivity
- an intentional behavior change

Document intentional behavior changes.

---

# 15. Test Fixtures

Tests should not depend on undocumented local files.

Prefer version-controlled, minimal fixtures where appropriate.

Large media assets should only be tracked when repository policy permits them.

Do not make ordinary unit tests require:

- GPU availability
- external APIs
- internet access
- large model downloads
- local-only benchmark videos

unless the test is explicitly an integration or system test.

---

# 16. Rendering and Media Changes

Changes involving visual or media output require extra care.

Where appropriate validate:

- dimensions
- timing
- frame count
- timestamps
- layout states
- visual output
- encoding success

Avoid assuming pixel-identical output across different:

- operating systems
- font installations
- Pillow versions
- FFmpeg versions
- rendering backends

Use deterministic comparisons where the environment supports them.

---

# 17. Generated Files and Artifacts

Do not commit generated artifacts unless they are intentionally part of the
repository.

Examples typically excluded:

- temporary videos
- rendered frames
- caches
- virtual environments
- model weights
- downloaded datasets
- profiling dumps
- scratch files

Respect `.gitignore`.

Do not delete tracked fixtures or benchmark references without verifying their
purpose.

---

# 18. Secrets and Privacy

Never commit:

- API keys
- tokens
- passwords
- credentials
- `.env` secrets
- private URLs containing credentials

Do not print secrets into logs or test output.

Do not move secrets into source code as a workaround.

---

# 19. Git Hygiene

Keep changes focused.

Do not modify unrelated files.

Avoid formatting entire files unless formatting is part of the task.

Before completion:

- inspect the diff
- remove temporary edits
- ensure no debug artifacts remain
- ensure generated files are not accidentally included

Commit messages should describe the actual change.

Do not rewrite repository history unless explicitly requested.

---

# 20. Documentation

Update documentation when behavior, APIs, configuration, or architecture
meaningfully changes.

Do not duplicate detailed architecture across many files.

Use:

- `AGENTS.md` for stable agent instructions
- README for user/developer entry points
- `docs/` for deeper technical design
- code comments for local implementation reasoning

Temporary plans and active-task notes should not be placed in this root file.

---

# 21. Comments

Write comments that explain WHY something exists when the reason is not obvious.

Avoid comments that simply repeat the code.

Document:

- compatibility constraints
- unusual algorithms
- non-obvious performance choices
- externally imposed behavior
- fragile assumptions

Remove outdated comments when implementation changes.

---

# 22. Naming

Prefer names that describe domain meaning rather than implementation history.

Good:

`resolve_style_behavior`
`caption_timeline`
`placement_score`

Avoid unnecessary version-oriented or temporary names for new code unless the
version itself is semantically important.

Do not rename established public APIs solely for stylistic preference.

---

# 23. Legacy Code

Do not delete code merely because it looks old.

Before removing legacy code:

1. search for usages
2. inspect tests
3. inspect scripts and CLI paths
4. inspect serialized/config compatibility
5. verify whether external callers may rely on it

If uncertain, preserve it or deprecate it explicitly.

---

# 24. External Services and Models

Do not add network calls, external APIs, or model downloads unless the task
requires them.

Keep integrations isolated behind clear boundaries.

Do not make core deterministic logic dependent on network availability.

When model inference is involved:

- keep loading separate from business logic
- avoid loading the same model repeatedly
- make device/runtime assumptions explicit
- fail clearly when optional dependencies are unavailable

---

# 25. Scripts

Scripts may orchestrate production modules but should avoid duplicating
production logic.

If a script and production code implement the same algorithm, prefer extracting
shared logic into an appropriate module.

Do not make the core package depend on scripts.

---

# 26. CLI

CLI code should:

- parse arguments
- validate user input
- construct configuration
- call application logic
- report results/errors

Avoid implementing substantial domain logic directly in CLI handlers.

Preserve existing arguments unless a task explicitly changes them.

---

# 27. Benchmarks

Benchmark tooling should measure behavior, not define production behavior.

Avoid production code depending on benchmark-specific paths or naming schemes.

Keep benchmark metadata deterministic where possible.

Do not overwrite reference results without explicitly confirming that the
behavior change is intentional.

---

# 28. Code Style

Follow the existing project conventions.

Prefer:

- readable Python
- clear typing
- small focused functions
- explicit data flow
- straightforward control flow

Avoid clever abstractions that make debugging harder.

Do not introduce a new formatting/linting system unless requested.

---

# 29. Completion Checklist

Before declaring a task complete:

1. Review the final diff.
2. Confirm requested behavior is implemented.
3. Confirm unrelated behavior was not changed.
4. Run relevant tests.
5. Run broader regression tests when warranted.
6. Remove temporary/debug files.
7. Check for accidental dependency changes.
8. Check for secrets.
9. Summarize files changed.
10. State any known limitations or intentionally postponed issues.

---

# 30. Default Engineering Principle

When multiple solutions are valid, prefer the solution that:

1. solves the current problem,
2. preserves existing behavior,
3. introduces the least unnecessary complexity,
4. keeps responsibilities clear,
5. remains easy to change later.

Do not optimize the codebase for imagined future requirements.

---

# 31. Permanent Caption Product Rules

## 1. Subtitle Modes & Placement Contracts
- **NORMAL Mode**: Rule-driven, conventional, and safe. Production candidate
  generation excludes all top/upper anchors. Manual top requests resolve to
  `BOTTOM_CENTER_SAFE`. NORMAL uses `BOTTOM_CENTER_SAFE` by default. Its sole
  automatic placement exception is a deterministic safety escape to
  `MIDDLE_CENTER_SAFE` when high-confidence `FORBIDDEN` occupancy makes the
  default anchor illegal over the actual display interval. This exception does
  not enable creative/adaptive placement. If both candidates are forbidden,
  select the deterministic least-bad candidate and mark the result degraded.
- **CREATIVE Mode**: Policy-driven and expressive. Creative placement belongs
  to individual design systems via `CreativePolicy.allowed_placements`. While
  current production enforces portrait restrictions (`BOTTOM_CENTER_SAFE`,
  `MIDDLE_CENTER_SAFE`), creative placement vocabulary is owned by the resolved
  policy, not a monolithic global aesthetic rule.
- **Global Technical Safety Invariants**: Irrespective of mode or policy, the
  engine enforces technical safety globally: captions must remain completely
  within the renderable frame, never violate non-clipping geometry, and preserve
  configured platform safe zones.

## 2. Placement Safety Ownership
- **Layer 3** owns policy-level and visual candidate safety: interpreting
  Layer 1 visual evidence (faces, subjects, clutter), scoring candidate zones,
  and selecting anchors within the policy's allowed vocabulary.
- **Layer 4** owns deterministic geometry, containment, wrapping, and fitting:
  text measurement, line breaking, bounding box resolution, and hard margin clamping.

## 3. Anchor & Cut Stability
One continuously visible caption block owns one base anchor and X/Y for its
entire display segment. Local word animation may change opacity, scale, glow,
or reveal; it must not change the base placement. Keep position across cuts
during speech. Trim silent post-speech hold at a cut instead of moving it.

## 4. Subsystem Ownership Boundaries
Layers 0–5 define modular ownership boundaries rather than a rigid numeric
sequential execution chain. Runtime pipeline orchestration may interleave
Layer 1 (understanding/vision) and Layer 2 (speech/chunking) stages based on
pipeline dependency needs, while preserving strict dependency and ownership direction.

## 5. Production Renderer Authority
Validated styling features belong in the normal pipeline and existing renderer.
Comparison tooling may invoke that pipeline with feature flags, but must not
implement a separate styling or subtitle rendering path.

---

# 32. Dedicated Benchmark and Evaluation Inputs

Do NOT use videos from `benchmarks/inputs/` for new evaluations, exports, or benchmarks.
Always use the dedicated videos located in `assets/inputs/`:
- Portrait videos:
  - `assets/inputs/asus_product_tech.mp4` (720x1280)
  - `assets/inputs/dying_father_promise_story_clip.mp4` (720x1280)
- Landscape videos:
  - `assets/inputs/tom_holland_social_anxiety_01.mp4` (1886x1060)
  - `assets/inputs/how_to_speak_better_clip.mp4` (1886x1060)
  - `assets/inputs/psychology_of_discipline_clip.mp4` (1886x1060)
  - `assets/inputs/smriti_mandhana_emotions_interview_clip.mp4` (1886x1060)
  - `assets/inputs/breaking_habits_neural_trick_clip.mp4` (1886x1060)
  - `assets/inputs/you_are_not_lazy_motivation_clip.mp4` (1886x1060)
