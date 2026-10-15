# Repository operating policy

## Purpose and authority

This is the permanent operating manual for agents working anywhere in this
repository: source, tests, tooling, benchmarks, documentation, assets, UI and Git.
MUST and MUST NOT are requirements; SHOULD is the default unless the task gives
a concrete reason to differ.

- Follow platform instructions and explicit user/task instructions first.
- Apply the most specific applicable AGENTS.md, then this root policy.
- Use current documentation and verified code/tests as implementation evidence.
  Historical notes, TODOs and filenames are not new requirements.
- Resolve conflicting or stale evidence by tracing current behavior.
- Keep feature contracts in their authoritative product/subsystem documentation.
  Do not append milestones, experiment logs or cleanup results to this policy.

**One obvious home per concept. Extend before creating. Git history preserves
history; the working tree describes the supported product.**

## 1. Start every substantial task with inspection

1. Inspect git status, git diff --stat and git diff before editing.
   Inspect git diff --cached as well when staged changes exist.
2. Read applicable instructions, README and relevant current documentation.
3. Inspect the implementation, its callers, dependencies and relevant tests.
4. Identify the canonical owner and trace the actual runtime before changing it.
5. Establish the regression baseline and the smallest coherent task boundary.

**SEARCH BEFORE ASSUMING.** Use rg / rg --files first where available.
Before claiming code is unused, search imports, symbol references, tests,
scripts, docs, CLI/web callers, configuration and serialization/loading paths.
Check external boundaries before declaring compatibility unnecessary.
Do not infer runtime ownership from a filename or an abandoned experiment.

## 2. Repository ownership

| Location | Owns | Must not become |
|---|---|---|
| magic_hour_subtitles/ | Supported product/runtime modules and shared contracts | Experiment archive, developer scripts or import-shim collection |
| tests/ | Automated verification of current supported behavior and intentional fixtures | Preservation of obsolete internals |
| benchmarks/ | Reproducible definitions, manifests, evaluation specifications and approved references | Development diary or generated-media store |
| scripts/ | Reusable benchmark, diagnostic, maintenance and showcase tooling | Root-level pile of one-off helpers |
| docs/ | A small set of authoritative current guides | Per-day notes or duplicate architecture descriptions |
| assets/ | Required static assets with provenance/licenses | General file storage or generated preview gallery |
| web/ | Studio/UI code and static UI resources | A second implementation of runtime domain logic |
| Root files | Project configuration, packaging, entry guidance and this policy | Ad-hoc scripts, output media or scratch reports |

Existing local evaluation media under assets/inputs/ is a deliberate exception
to runtime-only assets. Use the dedicated inputs identified by current benchmark
documentation/manifests; their presence does not authorize tracking private media.
Numbered package layers are intentional ownership boundaries. Respect them without
assuming the numbering dictates runtime sequence. Shared contracts belong in
their existing owner; production MUST NOT depend on tests or developer scripts.

## 3. Before creating any file

Answer these questions before adding a file:

- Does an existing module already own this concept?
- Can that module be extended cleanly without mixing responsibilities?
- Does the new file introduce a distinct, stable responsibility?
- Would its name and purpose still make sense six months from now?
- Is it source/reference material, or only an experiment/generated artifact?

Default: **extend the existing owner before creating a new module**.
Do not create unused interfaces, registries, factories, wrappers or service layers.
A new file needs a concrete role and a justified canonical location.
Do not add root-level convenience modules just to shorten imports.

When replacing an internal implementation:
**migrate callers → verify behavior → delete the superseded implementation**.
Keep both only for an intentional supported runtime distinction, an evidenced
external compatibility requirement, or a documented incomplete migration.

## 4. Names and versions

Names MUST describe responsibility or behavior, not development chronology.
Do not introduce permanent names such as foo_v2.py, foo_new.py, foo_final.py,
foo_updated.py, foo_backup.py, foo_old.py, foo_temp.py or foo_test2.py.
The same rule applies to symbols, flags, test names, directories and doc titles.

Version/phase/stage labels are permitted only for:

- Externally defined protocols, schemas or APIs.
- Required serialized compatibility.
- Benchmark methodology that explicitly compares versions.
- A temporary active migration that genuinely needs both implementations.

Document the reason and boundary. Temporary migration names need a removal
condition and MUST disappear when migration completes.
Existing schema identifiers or deferred migrations are not authorization to
spread version naming into new architecture.

## 5. Canonical imports and dependency direction

- Every module MUST have one canonical import location.
- Import directly from its owner; migrate internal callers when files move.
- Do not create convenience shims, redirect modules, duplicate exports or
  sys.modules aliases merely to preserve old repository imports.
- Avoid circular public-alias architectures and reverse dependencies.
- Shared models/utilities support domain logic; orchestration coordinates it.
- CLI/web handlers validate input, construct configuration and call domain logic.
  Keep substantial algorithms in their existing runtime owner.

An intentional package export is acceptable when it defines a supported API;
it must not create a competing architecture or hide import-cycle problems.

## 6. Compatibility and deprecation

Before adding an alias, deprecated wrapper, compatibility flag or enum alias,
identify the actual external consumer or saved-artifact contract requiring it.
Repository tests alone do not justify an obsolete API.
A supported runtime alternative is not automatically a compatibility shim.

With no external requirement, migrate repository callers and remove the old API.
Locate necessary compatibility at serialization, saved-artifact loading or
external-input boundaries instead of spreading it through runtime modules.

Every retained compatibility/deprecation mechanism MUST record:

- The consumer/contract and reason it exists.
- The owning boundary/module.
- Its removal condition and how that condition will be verified.

Avoid indefinite deprecation. Internal retirement means caller migration,
verification and deletion. External API retirement may need a documented window.
Do not delete a protective fallback or persisted-data adapter merely to reduce
file count. If acceptance evidence is missing or regressions appear, defer with
the exact blocker; do not invent proof that the migration is safe.

## 7. Experiments have an exit

Use purpose-based benchmark/evaluation areas, ignored local output directories,
or an isolated branch/worktree for experiments.
Do not create permanent production modules just to try an idea.
Experimental definitions may be versioned when reproducible and reusable;
experimental runtime/output scaffolding must not pollute production.

Promote an experiment only after:

1. Evidence/benchmarks demonstrate value without unacceptable regressions.
2. The production owner and supported contract are identified.
3. Appropriate production tests and integration are present.
4. Superseded implementation and experimental scaffolding are removed.
5. Current documentation is updated.

At completion: **PROMOTE or DELETE**.
A paused experiment requires an explicit owner, status and acceptance/removal
condition in its evaluation context; it must not remain an unexplained runtime
branch. Do not leave abandoned evaluation selectors in production orchestration.

## 8. Generated artifacts and large files

Generated output is not source. Keep rendered videos, screenshots, contact
sheets, PDFs/DOCX reports, preview galleries, temporary CreativePlans, benchmark
media, debug images, logs, profiles, local reports and JSON dumps untracked.

Use existing ignored locations: benchmarks/generated/, outputs/, artifacts/
or .tmp/ as appropriate. Check git check-ignore before generating new output;
file extensions and directory names alone do not prove a file is ignored.
Do not add source definitions to ignored output directories.

Tracking exceptions must be intentional and documented: small golden fixtures,
curated test references or explicitly approved benchmark reference material.
Before adding a binary, verify runtime/test need, provenance, redistribution
rights, repository size cost and whether external/local storage suffices.
Large binaries require explicit justification; private media also requires
explicit approval. Never weaken ignore rules to publish an incidental artifact.
Do not delete tracked fixtures/references before identifying their consumers.

Remove your disposable scratch files when finished. Retain only intentional
ignored evidence useful for review, report its location, and preserve others'
local files. Never treat all ignored files as disposable.

## 9. Benchmark management

Organize benchmarks by purpose, not day/phase/finality:

| Area | Contents |
|---|---|
| benchmarks/datasets/ | Dataset metadata and provenance |
| benchmarks/manifests/ | Reproducible run inputs, labels and configuration |
| benchmarks/competitor/ | Curated comparison schemas and review guidance |
| benchmarks/evaluations/ | Intentional evaluation specifications/reference metrics |
| benchmarks/generated/ | Ignored generated results |

Put reusable runners in scripts/benchmark/.
Read docs/BENCHMARKING.md and the current manifest before running evaluations.
Use dedicated assets/inputs/ media for new evaluations; do not use retired
default datasets or silently transfer labels to different footage.
Record input identity, configuration, environment and expected/measured metrics.
Benchmarks measure production behavior; they MUST NOT define runtime behavior
through benchmark paths or naming. Comparison tools must invoke production logic.
Do not overwrite reference results without explicit authorization for that update.
A zero exit code alone does not establish media quality or acceptance.

## 10. Script management

Use scripts/benchmark/, scripts/diagnostics/, scripts/maintenance/ or
scripts/showcase/ for reusable tooling. Existing launchers such as
scripts/run_web.py may stay at their established location.
Do not add new one-off Python files directly under scripts/ or the repository root.

Before adding a script, decide whether the task belongs in a test, an existing
tool, or an ad-hoc local command.
Scripts SHOULD expose clear inputs/output destinations and fail with context.
Reuse production modules; do not duplicate algorithms or create alternate
rendering/styling paths. Remove completed one-off helpers unless reuse is clear.

## 11. Tests and behavior baselines

Tests MUST protect current supported behavior, including external compatibility.
Organize/name them by subsystem or product responsibility.
During refactors, migrate useful assertions, preserve regression coverage and
remove assertions whose sole purpose is protecting deleted internals.

Behavior migration: **capture baseline → implement → compare → explain changes**.
Do not rewrite expected results merely to make failures pass.
Distinguish regressions, pre-existing failures, environment/fixture issues and
intentional behavior changes; report each with evidence.

Ordinary unit tests SHOULD be deterministic and require no GPU, network,
external service, model download or undocumented local video.
Keep fixtures minimal and versioned where appropriate; clearly separate
integration/system tests with explicit environment requirements.

Run checks proportionate to the change: targeted tests first, broader regression
checks when shared contracts or ownership change. Use project-defined tools and
the existing environment; do not introduce a lint/test system without need.
Documentation-only edits need content/link/diff verification, not media exports.

## 12. Documentation

Update the authoritative document instead of creating a Markdown file for every
day, experiment or refactor. README owns entry guidance; docs/ owns deeper guides.
Current homes are [architecture](docs/ARCHITECTURE.md),
[product/templates](docs/TEMPLATES.md), [benchmarking](docs/BENCHMARKING.md),
[fonts/assets](docs/FONT_LIBRARY.md) and [placement](docs/PLACEMENT.md).
Add a guide only for a distinct need.

Architecture/API/configuration changes MUST update their documentation in the
same work. Remove misleading duplicates and obsolete instructions.
Git history or external reports preserve historical implementation narratives.
Previously retained audit evidence does not establish a pattern for new diaries.
AGENTS.md owns operating rules; it MUST NOT duplicate algorithms, thresholds,
template catalogs, pipeline special cases or current benchmark scores.

## 13. Refactors, scope and behavior changes

Prefer the smallest coherent change. Do not combine feature work, architecture
rewrites, cleanup, dependency upgrades, mass formatting and benchmark redesign
unless they cannot reasonably be separated within the authorized task.

Refactors should reduce duplication/concepts and clarify ownership, not merely
move files while retaining every old wrapper.
Verify output/API equivalence, migrate callers, remove superseded code and update
tests/docs. Cleanup MUST NOT silently change pixels, timing, segmentation,
placement, fonts, motion, serialization or public entry behavior.
Make intentional differences explicit, test/benchmark them and document migration.
Preserve verified CreativePlan serialization/replay contracts where applicable;
schema compatibility belongs at the artifact boundary, not in product naming.
Unrequested useful work should be reported separately, not implemented.

## 14. Debugging and implementation discipline

Reproduce, trace and isolate the root cause before patching a symptom.
Check logs, types, state, APIs, dependencies, configuration and relevant callers.
Reuse existing utilities; prefer explicit data flow and small focused functions.
Keep configuration with its owner; avoid duplicated values and mutable globals.
Use types when they improve correctness, not merely to add abstraction.
Fail clearly with actionable context. Broad catches belong at deliberate
application boundaries; documented fallbacks must expose their reason.
Do not swallow unexpected failures or leave temporary debug prints/dumps.
Preserve established UI design unless redesign is explicitly requested.

## 15. Dependencies, services and assets

Before adding dependencies, check existing packages/stdlib, maintenance,
licensing, size, deployment, offline requirements and CPU/GPU implications.
Do not add a heavyweight package for a tiny helper or upgrade unrelated versions.
Update the repository's dependency declarations and justify necessary additions.

Do not introduce network calls or model downloads unless the task requires them.
Keep integrations/model loading separate from deterministic business logic.
Make device assumptions, concurrency, timeouts, caching and fallbacks explicit;
reuse expensive resources safely instead of repeatedly loading them.
For AI work, consider deterministic alternatives, evaluation, latency, cost,
retrieval/routing where relevant, hallucination control and failure behavior.
Validate font/static-asset provenance and redistribution rights before adding.
Do not assume local installed assets may be redistributed.

## 16. Performance and visual/media verification

Capture a baseline before optimizing. Report before/after measurements, hardware,
input/configuration, memory/runtime tradeoffs and quality regressions.
Do not trade correctness for speed or optimize based only on intuition.

For visual/media changes, verify applicable dimensions, durations, frame counts,
timestamps, layout states, encoding/audio and before/after output.
Account for fonts, operating systems, library versions and rendering backends
when judging pixel differences. Keep comparisons reproducible.
Risky production migrations need benchmark acceptance; a smaller tree or faster
run is not sufficient proof. Do not replace fallbacks with failing alternatives.

## 17. Git safety and concurrent work

Treat all pre-existing staged/unstaged/untracked work as potentially user-owned.
Unexpected changes may belong to another agent; inspect and preserve them.
Before editing an already modified file, inspect its diff and make the smallest
compatible edit. Do not clean up work outside the assigned scope.
When overlap cannot be resolved safely, stop the conflicting work and report it.

MUST NOT discard unrelated changes, reset/switch over user work, mass-format
unrelated files, or clean untracked files without inspection.
git reset --hard, git clean -fd, git checkout -- ., git restore ., history
rewriting and force pushes require explicit authorization for that action/scope.
A request to fix code or commit does not authorize destructive Git operations.
Recheck status/diff at completion; distinguish task edits from concurrent work.
Do not claim a clean worktree when known pre-existing changes remain.

## 18. Branches and worktrees

Prefer isolation for large/risky experiments or overlapping work.
Do not create branches for trivial changes.
Inspect uncommitted work before switching; never strand, overwrite or silently
move user changes. Confirm the actual starting ref rather than guessing.
Branch names MUST describe intent. Use the configured codex/ prefix unless the
user specifies another name, e.g. codex/fix-placement-safety.
Retire task-owned temporary worktrees only after preserving required results;
do not remove user-owned checkouts.

## 19. Commits require explicit permission

Default: **modify → verify → report → leave uncommitted**.
Agents MUST NOT commit automatically because work is finished.
Commit only when the user explicitly requests it; authorization to edit is not
authorization to stage or commit. Do not alter an existing staging selection
unless staging is requested or part of an explicitly requested commit.

When authorized: use logical commits, one concern per commit, with corresponding
tests/docs. Inspect git diff --cached and the staged file list before committing.
Do not bundle unrelated user/concurrent work, even within an overlapping file.
Use precise feat(...), fix(...), refactor(...), test(...), docs(...) or chore(...)
messages; avoid updates, changes, final and fix stuff.

## 20. Pushes and GitHub

MUST NOT push or open a PR without explicit authorization for that action.
Permission to commit does not authorize pushing; permission to push does not
authorize opening a PR. Do not publish issues/comments or other GitHub messages
without authorization to do so.
Treat main as production history; do not use GitHub as an artifact dump.
Never force-push shared branches without explicit authorization.

Before publishing, inspect status, included commits and their diffs, target
repository/remote and branch; run required checks; verify no secrets, generated
junk or unrelated concurrent work is included.
When asked to prepare a PR, provide the problem, approach, behavior impact,
tests, benchmark impact and deferred issues. Keep durable collaboration context
clear; preparation alone does not authorize publishing.
For a PR actually created/updated, describe the final change and verified limits.

## 21. Secrets, private data and licensing

MUST NOT commit API keys, tokens, passwords, credentials, cookies, private keys,
.env secrets, credential-bearing private URLs or unauthorized private media.
Do not print secrets into logs or move them into source as a workaround.
Check new/staged files for sensitive content before any authorized commit.
Do not track assets without redistribution rights; runtime need does not grant
a license. Source control is not general storage for models, datasets or media.

## 22. Completion and self-cleanup

Before declaring a substantial task complete:

1. Review the final diff and confirm the requested result.
2. Verify relevant behavior; report checks, failures and unverified paths.
3. Inspect new files, artifacts, dependencies, secrets and documentation.
4. Remove task-owned disposable files and accidental duplicate/old code.
5. Recheck git status, including staged and untracked files.
6. Preserve and explain unrelated/concurrent changes.
7. Report what changed, files changed, tests/benchmarks, behavior impact,
   remaining risks/deferred items, Git status and whether anything was
   committed or pushed.

Self-check: did I duplicate a concept, add an unnecessary file/wrapper, leave a
superseded implementation, introduce chronological naming, leave stale docs,
generate tracked junk, or mix in someone else's work?
Fix unnecessary complexity within scope before finishing.
Do not claim success with unresolved regressions or unexplained files.
When an existing failure or acceptance blocker prevents completion, state it
precisely instead of hiding it or forcing deletion.
