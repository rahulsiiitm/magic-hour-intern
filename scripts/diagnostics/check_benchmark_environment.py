"""Check whether the local environment is ready to run video benchmarks."""

from __future__ import annotations

import argparse
import importlib
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from magic_hour_subtitles._0_media.ffmpeg import get_ffmpeg_version
from scripts.benchmark.utils import (
    load_manifest,
    repository_root,
    resolve_manifest_input,
)


DEFAULT_MANIFEST = Path(__file__).resolve().parents[2] / "benchmarks" / "manifests" / "production" / "canonical.json"
REQUIRED_BENCHMARK_DIRS = (
    "inputs",
    "baseline_outputs",
    "veed_outputs",
    "metadata",
    "reports",
    "reports/media",
)


@dataclass(frozen=True)
class CheckResult:
    level: str
    message: str

    @property
    def blocking(self) -> bool:
        return self.level == "ERROR"


def is_virtual_environment(
    *,
    prefix: str | None = None,
    base_prefix: str | None = None,
    environ: dict[str, str] | None = None,
) -> bool:
    """Detect venv, virtualenv, and Conda without platform-specific commands."""
    prefix = sys.prefix if prefix is None else prefix
    base_prefix = getattr(sys, "base_prefix", sys.prefix) if base_prefix is None else base_prefix
    environ = os.environ if environ is None else environ
    return (
        prefix != base_prefix
        or bool(environ.get("VIRTUAL_ENV"))
        or bool(environ.get("CONDA_PREFIX"))
    )


def check_import(
    module_name: str,
    display_name: str,
    *,
    importer: Callable[[str], Any] = importlib.import_module,
) -> tuple[CheckResult, Any | None]:
    """Import one dependency and return a readable result without raising."""
    try:
        module = importer(module_name)
    except Exception as exc:
        return CheckResult(
            "ERROR",
            f"{display_name} import failed: {exc.__class__.__name__}: {exc}",
        ), None
    version = getattr(module, "__version__", None)
    suffix = f" ({version})" if version else ""
    return CheckResult("OK", f"{display_name} installed{suffix}"), module


def collect_environment_results(manifest_path: Path) -> list[CheckResult]:
    """Collect all checks; missing benchmark media remains non-blocking."""
    results: list[CheckResult] = []
    version = sys.version_info
    python_label = f"Python {version.major}.{version.minor}.{version.micro}"
    results.append(CheckResult(
        "OK" if version >= (3, 9) else "ERROR",
        python_label if version >= (3, 9) else f"{python_label}; Python 3.9+ is required",
    ))
    results.append(CheckResult(
        "OK" if is_virtual_environment() else "WARN",
        "Virtual environment active"
        if is_virtual_environment()
        else "No virtual environment detected; an isolated environment is recommended",
    ))

    try:
        ffmpeg_version = get_ffmpeg_version()
        results.append(CheckResult("OK", f"FFmpeg available ({ffmpeg_version})"))
    except Exception as exc:
        detail = str(exc).rstrip(".")
        results.append(CheckResult(
            "ERROR",
            f"FFmpeg unavailable: {detail}. Install imageio-ffmpeg or system FFmpeg.",
        ))

    imported: dict[str, Any | None] = {}
    for module_name, display_name in (
        ("faster_whisper", "faster-whisper"),
        ("ctranslate2", "ctranslate2"),
        ("ultralytics", "Ultralytics"),
        ("cv2", "OpenCV"),
        ("PIL", "Pillow"),
        ("numpy", "NumPy"),
    ):
        result, module = check_import(module_name, display_name)
        results.append(result)
        imported[module_name] = module

    ctranslate2 = imported.get("ctranslate2")
    if ctranslate2 is None:
        results.append(CheckResult("WARN", "CUDA availability not checked because ctranslate2 failed to import"))
    else:
        try:
            device_count = int(ctranslate2.get_cuda_device_count())
        except Exception as exc:
            results.append(CheckResult("WARN", f"CUDA availability check failed: {exc}"))
        else:
            results.append(CheckResult(
                "OK" if device_count > 0 else "WARN",
                f"CUDA available through ctranslate2 ({device_count} device(s))"
                if device_count > 0
                else "CUDA unavailable through ctranslate2; CPU fallback will be slower",
            ))

    root = repository_root(manifest_path)
    font_path = root / "assets" / "fonts" / "Montserrat" / "static" / "Montserrat-Bold.ttf"
    results.append(CheckResult(
        "OK" if font_path.is_file() else "ERROR",
        f"Bundled font found: {font_path}"
        if font_path.is_file()
        else f"Bundled font missing: {font_path}",
    ))

    benchmark_dir = root / "benchmarks"
    for relative in REQUIRED_BENCHMARK_DIRS:
        directory = benchmark_dir / relative
        results.append(CheckResult(
            "OK" if directory.is_dir() else "ERROR",
            f"Benchmark directory exists: {directory}"
            if directory.is_dir()
            else f"Benchmark directory missing: {directory}",
        ))

    try:
        videos = load_manifest(manifest_path)
    except ValueError as exc:
        results.append(CheckResult("ERROR", f"Benchmark manifest invalid: {exc}"))
        return results

    results.append(CheckResult("OK", f"Benchmark manifest valid ({len(videos)} video(s))"))
    if not videos:
        results.append(CheckResult("WARN", "Benchmark manifest has no video entries yet"))
    for video in videos:
        input_path = resolve_manifest_input(manifest_path, video["input"])
        results.append(CheckResult(
            "OK" if input_path.is_file() else "WARN",
            f"{video['id']} input found: {input_path}"
            if input_path.is_file()
            else f"{video['id']} input not found: {input_path}",
        ))
        veed_path = benchmark_dir / "veed_outputs" / f"{video['id']}.mp4"
        results.append(CheckResult(
            "OK" if veed_path.is_file() else "WARN",
            f"{video['id']} Veed output found: {veed_path}"
            if veed_path.is_file()
            else f"{video['id']} Veed output not found: {veed_path}",
        ))
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    results = collect_environment_results(args.manifest.resolve())
    for result in results:
        print(f"[{result.level}] {result.message}")
    ready = not any(result.blocking for result in results)
    print()
    print(f"Environment ready for benchmarking: {'YES' if ready else 'NO'}")
    return 0 if ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
