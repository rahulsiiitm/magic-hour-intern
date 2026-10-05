# Benchmarking

Use the dedicated `assets/inputs/` videos for new runs. Never use
`benchmarks/inputs/`. Generated videos, frames, reports and caches stay local;
bundled fonts, the required detector and small intentional fixtures remain tracked.

| Directory | Purpose |
|---|---|
| `datasets/canonical/` | Dataset metadata; videos live in assets |
| `datasets/competitor/` | External source provenance |
| `manifests/production/` | Canonical inventory, content labels, reviewed profiles |
| `manifests/speech/`, `manifests/placement/` | Subsystem evaluation manifests |
| `manifests/visual/`, `manifests/competitor/` | Reviewed visual labels and matched exports |
| `competitor/reviews/` | Review schema and guidance |
| `evaluations/` | Small intentional evaluation specifications |
| `generated/` | Ignored generated results |

The canonical inventory contains ASUS and dying-father portrait clips, and
Tom Holland, speaking-better, discipline, Smriti Mandhana, breaking-habits and
not-lazy landscape clips. Preserve reviewed labels; never transfer old labels to
different footage. Each loader defines its manifest-relative paths; the canonical
generation manifest uses checkout-relative `input`. The shared loader discovers
the project marker, so nested manifests resolve correctly.

```powershell
python -m pytest -q
python -m scripts.diagnostics.check_benchmark_environment
python -m scripts.benchmark.run_canonical_production_benchmark
python -m scripts.diagnostics.template_smoke --output benchmarks/generated/template-before
python -m scripts.diagnostics.template_smoke --output benchmarks/generated/template-after --compare benchmarks/generated/template-before/snapshot.json --render
```

The production benchmark runs the real pipeline and a CLI invocation. It requires
local ASR/alignment/vision assets and local creative models when enabled. Report
per-clip errors: process exit zero alone does not prove export success. Offline
frame checks use fixed speech and the production compiler/layout/replay/compositor;
they do not replace the full benchmark.

Scripts are grouped into benchmark, diagnostics, maintenance and showcase.
`scripts/run_web.py` remains the Studio launcher. Prefer `python -m scripts.…` for
package imports. Historical one-off podcast renderers and contextual-evaluation
scripts are removed. Retained helpers may still reference old metadata/internal
style flags: compatibility tooling, not product architectures. Do not run their
retired-media defaults; supply dedicated inputs/current metadata. Remaining
dataset migration is explicitly deferred.

Benchmarks measure behavior, not define it. Comparison tools must use production
styling/rendering. Keep small intentional golden fixtures; historical development
reviews remain in Git history. Cleanup archives are outside the checkout.

Chunker consolidation needs segmentation/timing comparison on dedicated inputs.
Placement consolidation needs portrait/landscape face safety, subject proximity,
forbidden occupancy, cut stability, empty-space use and fallback acceptance.
Passing structural tests does not change either default.

The cleanup chunker comparison uses reconstructed timed words from all eight
canonical CreativePlans. Every clip has different greedy/phrase-aware segmentation;
retain both implementations and the feature flag. Reproduce the comparison with
`python -m scripts.diagnostics.audit_chunkers` after the production benchmark.
