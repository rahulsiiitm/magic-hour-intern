"""Export README template stills from real production renders.

Each still is one decoded frame of a CLI render (or CreativePlan replay) of a
dedicated ``assets/inputs`` clip, downscaled for the README. Renders live in
ignored output directories, so pass them explicitly:

    python -m scripts.showcase.generate_readme_assets \
        sara=benchmarks/generated/.../sara.mp4@12.4 \
        pastor=benchmarks/generated/.../pastor.mp4@23.5

Writes ``docs/images/template_<id>.jpg``. Record the render, its source clip and
the timestamp in the README caption so the still stays reproducible.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess

from magic_hour_subtitles._0_media.ffmpeg import get_ffmpeg_exe
from magic_hour_subtitles._3_creative.style.template_registry import TEMPLATE_CATALOG

OUTPUT_DIR = Path(__file__).resolve().parents[2] / "docs" / "images"
MAX_EDGE = 960


def parse_still(spec: str) -> tuple[str, Path, float]:
    """Parse ``template=render.mp4@seconds``."""
    template, _, rest = spec.partition("=")
    render, _, seconds = rest.rpartition("@")
    if template not in TEMPLATE_CATALOG:
        raise argparse.ArgumentTypeError(f"Unknown template id: {template!r}")
    path = Path(render)
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"Render not found: {path}")
    try:
        return template, path, float(seconds)
    except ValueError:
        raise argparse.ArgumentTypeError(f"Expected template=render.mp4@seconds, got {spec!r}") from None


def export_still(template: str, render: Path, seconds: float) -> Path:
    output = OUTPUT_DIR / f"template_{template}.jpg"
    scale = f"scale='if(gt(iw,ih),min({MAX_EDGE},iw),-2)':'if(gt(iw,ih),-2,min({MAX_EDGE},ih))'"
    subprocess.run([get_ffmpeg_exe(), "-y", "-loglevel", "error", "-ss", f"{seconds:.3f}", "-i", str(render),
                    "-frames:v", "1", "-vf", scale, "-q:v", "4", str(output)],
                   check=True, stdin=subprocess.DEVNULL)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stills", nargs="+", type=parse_still, metavar="TEMPLATE=RENDER@SECONDS")
    args = parser.parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for template, render, seconds in args.stills:
        print(export_still(template, render, seconds))


if __name__ == "__main__":
    main()
