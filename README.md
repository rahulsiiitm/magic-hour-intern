# Magic Hour caption engine

Local word-timed captions with shared understanding, speech, creative planning,
measured layout and deterministic rendering. Product modes are NORMAL and CREATIVE;
CREATIVE supports seven manual templates. Auto Designer is future work.

Requires Python 3.10+ and the declared dependencies. From a source checkout:

```powershell
python -m pip install -e ".[test]"
python -m src input.mp4 -o normal.mp4 --subtitle-mode normal --no-ai-creative --no-ai-vision
python -m src input.mp4 -o creative.mp4 --caption-style-preset inline_accent --no-ai-creative --no-ai-vision
python scripts/run_web.py --host 127.0.0.1 --port 8080
python -m pytest -q
```

Tests are organized by subsystem. The suite protects speech timing, placement
safety, current templates, saved-plan compatibility, real encoded exports and
Studio media boundaries. Font cases validate each registered asset rather than
repeating one scenario. Older chunker and renderer tests remain while those
runtime paths and saved formats are supported. Use `pytest` file paths or `-k`
for focused checks; run the full suite after changes across shared boundaries.

ASR and vision require local model assets. Optional contextual planning uses the
configured provider and falls back to deterministic treatment when unavailable.
The CLI enables contextual planning/vision by default; these examples explicitly
disable those optional calls. Run `python -m src --help` for configuration.
Approved CreativePlans replay without inference.

```text
video -> media -> understanding + speech -> creative -> CreativePlan
      -> layout approval -> deterministic render -> output
```

`src/_0_media` through `src/_5_render` preserve ownership boundaries; `src/core`
contains shared contracts. `src/pipeline.py` is the production orchestrator.
`web/` is the local Studio. Tools live in
`scripts/{benchmark,diagnostics,maintenance,showcase}`. Dedicated evaluation videos
live in `assets/inputs`; generated results are ignored.

- [Architecture and replay](docs/ARCHITECTURE.md)
- [Current templates](docs/TEMPLATES.md)
- [Benchmarking](docs/BENCHMARKING.md)
- [Fonts and asset validation](docs/FONT_LIBRARY.md)
- [Placement and acceptance status](docs/PLACEMENT.md)
- [Cleanup audit](docs/REPOSITORY_CLEANUP_AUDIT.md)
- [Cleanup results and deferred migrations](docs/REPOSITORY_CLEANUP_RESULTS.md)

The default placement engine remains `legacy`; `spatiotemporal` is pending
acceptance. Renderer compatibility, persisted snapshots and chunker consolidation
remain protected migrations. No HQ integration is changed.
