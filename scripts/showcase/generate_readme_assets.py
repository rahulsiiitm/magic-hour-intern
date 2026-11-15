"""Export README template stills from real production renders.

Each still is decoded from a render (JSON API, CLI or CreativePlan replay) of a
dedicated ``assets/inputs`` clip. Renders live in ignored output directories,
so pass them explicitly, one or two per template:

    python -m scripts.showcase.generate_readme_assets \
        sara=benchmarks/generated/.../sara_portrait.mp4@4.2,benchmarks/generated/.../sara_landscape.mp4@7.5 \
        pastor=benchmarks/generated/.../pastor.mp4@23.5

With two renders the frames sit side by side at one height (portrait first),
so a template shows both orientations in one compact tile. Writes
``docs/images/template_<id>.jpg``. Record each render's clip and timestamp
where the README credits the stills so they stay reproducible.
"""
from __future__ import annotations

import argparse
from io import BytesIO
from pathlib import Path
import subprocess

from PIL import Image

from magic_hour_subtitles._0_media.ffmpeg import get_ffmpeg_exe
from magic_hour_subtitles._3_creative.style.template_registry import TEMPLATE_CATALOG

OUTPUT_DIR = Path(__file__).resolve().parents[2] / "docs" / "images"
MAX_EDGE = 960
TILE_HEIGHT = 320  # both frames of a paired still
GAP = 6


def parse_still(spec: str) -> tuple[str, list[tuple[Path, float]]]:
    """Parse ``template=render.mp4@seconds[,render.mp4@seconds]``."""
    template, _, rest = spec.partition("=")
    if template not in TEMPLATE_CATALOG:
        raise argparse.ArgumentTypeError(f"Unknown template id: {template!r}")
    frames = []
    for part in rest.split(","):
        render, _, seconds = part.rpartition("@")
        path = Path(render)
        if not path.is_file():
            raise argparse.ArgumentTypeError(f"Render not found: {path}")
        try:
            frames.append((path, float(seconds)))
        except ValueError:
            raise argparse.ArgumentTypeError(f"Expected template=render.mp4@seconds, got {spec!r}") from None
    if not 1 <= len(frames) <= 2:
        raise argparse.ArgumentTypeError(f"Give one or two renders per template, got {len(frames)}")
    return template, frames


def decode_frame(render: Path, seconds: float) -> Image.Image:
    png = subprocess.run([get_ffmpeg_exe(), "-loglevel", "error", "-ss", f"{seconds:.3f}", "-i", str(render),
                          "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"],
                         check=True, capture_output=True, stdin=subprocess.DEVNULL).stdout
    return Image.open(BytesIO(png)).convert("RGB")


def export_still(template: str, frames: list[tuple[Path, float]]) -> Path:
    output = OUTPUT_DIR / f"template_{template}.jpg"
    images = [decode_frame(render, seconds) for render, seconds in frames]
    if len(images) == 1:
        image = images[0]
        image.thumbnail((MAX_EDGE, MAX_EDGE), Image.Resampling.LANCZOS)
    else:
        scaled = [im.resize((round(im.width * TILE_HEIGHT / im.height), TILE_HEIGHT), Image.Resampling.LANCZOS)
                  for im in images]
        image = Image.new("RGB", (sum(im.width for im in scaled) + GAP * (len(scaled) - 1), TILE_HEIGHT), "white")
        x = 0
        for im in scaled:
            image.paste(im, (x, 0)); x += im.width + GAP
    image.save(output, quality=82, optimize=True, progressive=True)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stills", nargs="+", type=parse_still, metavar="TEMPLATE=RENDER@SECONDS[,RENDER@SECONDS]")
    args = parser.parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for template, frames in args.stills:
        print(export_still(template, frames))


if __name__ == "__main__":
    main()
