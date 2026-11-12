"""Speed table for a render worker: first render and restyle time per template.

Runs on the worker's own GPU through the production JSON API
(``magic_hour_subtitles.api.render``), so the numbers are what the backend
will see. Each template gets fresh caches for its first render, then a
restyle of the same video with another text colour (warm caches). Results go
to ``benchmarks/generated/<date>/worker-speed/`` (or ``--output``) as JSON
and a Markdown table. Renders run one at a time.

    python -m scripts.benchmark.worker_speed --video my_clip.mp4
    python -m scripts.benchmark.worker_speed --video my_clip.mp4 --template sara --template billboard
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import date
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

RESTYLE_COLOR = "#FFE45C"


def _render(video: Path, template: str, output: Path, overrides: dict) -> dict:
    from magic_hour_subtitles import api
    result = api.render({"schema": "render-request.v1", "input_video": str(video), "output_video": str(output),
                         "template": template, "overrides": overrides or None})
    if result["status"] != "ok":
        raise RuntimeError(f"{template}: {result['error']['code']}: {result['error']['message']}")
    return result


def measure(video: Path, templates: list[str], folder: Path) -> list[dict]:
    from magic_hour_subtitles import api
    catalog = {t["id"]: t for t in api.template_catalog()["templates"]}
    rows = []
    for template in templates:
        entry = catalog[template]
        if not entry["available"]:
            rows.append({"template": template, "skipped": entry["unavailable"]["message"]})
            continue
        caches = folder / "caches" / template  # Fresh per template: the first render computes everything.
        os.environ["MAGIC_HOUR_CACHE_DIR"] = str(caches)
        os.environ["MAGIC_HOUR_VISION_CACHE_DIR"] = str(caches / "vision_analyses")
        first = _render(video, template, folder / f"{template}.mp4", {})
        restyle = ({"text_color": RESTYLE_COLOR} if "text_color" in entry["controls"] else {})
        second = _render(video, template, folder / f"{template}-restyle.mp4", restyle)
        rows.append({"template": template, "video_seconds": first["video_seconds"],
                     "first_seconds": first["elapsed_seconds"], "restyle_seconds": second["elapsed_seconds"],
                     "restyle_reused": second["reused"], "restyle_change": restyle or "same request"})
        print(json.dumps(rows[-1]), flush=True)
    return rows


def table(rows: list[dict], worker: dict) -> str:
    gpu = worker["gpu"]["name"] if worker["gpu"] else "CPU only"
    lines = [f"Worker: {gpu}, engine {worker['engine_version']}", "",
             "| Template | Video (s) | First render (s) | x real time | Restyle (s) |", "|---|---|---|---|---|"]
    for row in rows:
        if "skipped" in row:
            lines.append(f"| {row['template']} | | skipped: {row['skipped']} | | |")
            continue
        factor = row["first_seconds"] / row["video_seconds"]
        lines.append(f"| {row['template']} | {row['video_seconds']:.1f} | {row['first_seconds']:.0f} | "
                     f"{factor:.1f} | {row['restyle_seconds']:.0f} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    from magic_hour_subtitles._3_creative.style.template_registry import FINAL_TEMPLATE_IDS
    from magic_hour_subtitles.provisioning import check
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--video", type=Path, required=True, help="A representative clip of the worker's own traffic.")
    parser.add_argument("--template", action="append", help="Template id (repeatable; default: every final template).")
    parser.add_argument("--output", type=Path, help="Result folder (default: benchmarks/generated/<date>/worker-speed).")
    args = parser.parse_args()
    if not args.video.is_file():
        parser.error(f"video not found: {args.video}")
    folder = args.output or REPO_ROOT / "benchmarks" / "generated" / date.today().isoformat() / "worker-speed"
    folder.mkdir(parents=True, exist_ok=True)
    worker = check()
    rows = measure(args.video.resolve(), args.template or list(FINAL_TEMPLATE_IDS), folder)
    (folder / "worker-speed.json").write_text(json.dumps({"worker": worker, "video": str(args.video), "rows": rows},
                                                         indent=2), encoding="utf-8")
    (folder / "worker-speed.md").write_text(table(rows, worker), encoding="utf-8")
    print(table(rows, worker))
    print(f"Saved in {folder}")


if __name__ == "__main__":
    main()
