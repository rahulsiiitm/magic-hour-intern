# Codebase audit — 11 September 2026

## Executive state

Magic Hour is a local, modular video-captioning system with a working V3 product path. The core flow is integrated: transcription and alignment → caption planning → optional category/creative policy → safe visual placement → optional foreground compositing → Pillow/FFmpeg output. It is no longer accurate to describe Creative Director V2, podcast placement V1.1, or V3 production stability as merely unconnected experiments.

The immediate engineering risk is not missing styling capability. It is release discipline around real encoded-video acceptance, output-artifact safety, and measured performance. Establish one reviewed V3 benchmark baseline before another visual or model upgrade.

## Evidence inspected

| Evidence | Result |
| --- | --- |
| Product entry points | `cli.py` routes to `pipeline.run_pipeline`; package command and `python -m` entry point are configured in `pyproject.toml`. |
| Pipeline integration | The orchestrator calls transcription, normalization/alignment, automatic classification, both chunkers, Creative Director V2, vision, general/podcast placement, occlusion, compositor, diagnostics, and SRT export. |
| Repository coverage | 60 test modules are present, including podcast-format routing coverage. |
| Local verification | `\.venv\Scripts\python.exe -m unittest discover -s tests -q` completed successfully: 688 unittest cases passed. |
| CI | GitHub Actions installs the package and runs unittest on Windows, Linux, and macOS for Python 3.10 and 3.12. |
| Historical change trail | Commits after the 3 September audit include production V3 placement restoration, podcast V1.1, numeric/chunk/hero fixes, and Creative Director V2. |

No fresh full benchmark render was run for this documentation audit. The audit distinguishes code/test evidence from real-video acceptance.

## Architecture assessment

### Healthy boundaries

- `pipeline.py` orchestrates and delegates domain work.
- Caption chunking/semantics, style policy, layout/placement, foreground compositing, and frame rendering live in separate modules.
- Production placement filters top and upper anchors and defaults to `bottom-center-safe`.
- Occlusion is evaluated after placement, preserving readable/safe placement instead of making captions chase subjects.
- `PipelineDiagnostics` is a useful completed-run contract for application and benchmark reporting.
- Benchmark/evaluation scripts are separate from runtime implementation, keeping experiments from defining the product path.

### Active complexity to manage

- Style/version compatibility remains represented in both `StyleConfig` and compatibility flags in `PipelineConfig`. It is normalized, but this is still a high-coupling area for new style work.
- Experimental modules and scripts coexist with production modules. New work must make its production/evaluation status explicit and must not import script logic into the package.
- Vision, acoustic alignment, and local model downloads create hardware/runtime variability beyond unit-test coverage.

## Verified current capabilities

| Capability | Current state | Evidence |
| --- | --- | --- |
| Local transcription and normalisation | Integrated | Pipeline stages and transcription/normalizer tests. |
| V3 phrase planning and semantic emphasis | Integrated; phrase chunker is opt-in | Pipeline routing and chunker/style tests. |
| Auto category policy | Integrated and opt-in; manual choices win | Content-classification and style-resolution tests. |
| Creative Director V2 | Integrated for V3 creative style | Pipeline import/routing plus dedicated V2 and production tests. |
| Scene-aware placement | Integrated | Vision, placement, pipeline, and regression tests. |
| Podcast stability / cut-tail behavior | Integrated for podcast/interview categories | Podcast V1.1, stability, and integration tests. |
| Behind-subject compositing | Integrated and explicit opt-in | Occlusion/planning/compositor tests; safety remains primary. |
| Cross-platform unit gate | Present | GitHub Actions workflow. |

## Risks and recommendations

| Priority | Risk | Why it matters | Next action |
| --- | --- | --- | --- |
| P0 | No current reviewed release baseline | Unit tests do not prove encoded visual/timing quality on current models/hardware. | Render selected manifest with the intended V3 command; record command, commit, diagnostics, and human review. |
| P1 | Output replacement on failed render | FFmpeg overwrite can leave a partial output where a known-good MP4 existed. | Stage output and promote only after MP4 and companion artifacts succeed; add forced-failure test. |
| P1 | Runtime degradation is permissive | Vision/occlusion fallbacks support usability, but benchmarks need to reveal rather than mask degraded runs. | Record structured degraded state in benchmark metadata and add strict benchmark mode. |
| P1 | Configuration is assembled in several interfaces | CLI, notebook, and scripts can drift in resolved defaults/diagnostics. | Extract a small shared resolver/reporting path; preserve existing public inputs. |
| P2 | Vision performance is unmeasured on current release | Historical data suggests it is expensive, but current system needs apples-to-apples profile. | Instrument one baseline render before changing seeks, batching, caching, or mask I/O. |
| P2 | Edge media behavior needs encoded-output gates | VFR, multiple streams, no audio, and extreme word widths are not pure-logic risks. | Add compact media smoke fixtures and explicit unsupported-input handling. |

## Explicit non-findings

- No failing local unit test was found.
- This audit does not certify rendering quality, latency, CUDA memory, model download behavior, or frozen executable packaging; each needs a real environment/run.
- Do not remove baseline/V1/V2 or either chunker without a deliberate compatibility decision.
- Do not begin with a broad renderer or architecture rewrite. Reduce release risk first.

## Next upgrade gate

Before coding the next major feature, create an evidence packet for the selected V3 baseline:

1. Start from a clean working tree and record the commit.
2. Run `python scripts/check_benchmark_environment.py` and dry-run baseline generation.
3. Render selected tracked clips with explicit command/configuration.
4. Save diagnostics and review MP4s for timing, glyph bounds, placement continuity, cut behavior, foreground safety, and audio preservation.
5. Record runtime, hardware, model/device, artifact size, fallback/degraded state, and human findings in a checked-in report.
6. Only then choose the smallest change addressing the highest-impact finding.

The [system architecture and upgrade guide](docs/SYSTEM_ARCHITECTURE.md) provides the runtime map and upgrade sequence.
