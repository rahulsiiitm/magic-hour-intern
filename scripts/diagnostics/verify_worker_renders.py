"""Acceptance run for a render worker: every template, look and user control.

Reads the worker's own catalog (``api.template_catalog``) and renders, through
the production JSON API, each offered template with its default look, each
other look, and once with every control it allows set; Normal mode is rendered
too. A render passes when the API reports ``ok``, the quality gate passes and
the export lasts as long as the source. It also sends requests that must be
refused and checks their error codes. Nothing here is specific to a template:
a newly added template or look is covered as soon as it is in the catalog.

Results go to ``benchmarks/generated/<date>/worker-renders/`` (or ``--output``)
as JSON and a Markdown table; the exit code is 0 only when everything passed.
Renders run one at a time and share one cache folder inside the result folder.

    python -m scripts.diagnostics.verify_worker_renders --video my_clip.mp4
    python -m scripts.diagnostics.verify_worker_renders --video my_clip.mp4 --template billboard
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

DURATION_TOLERANCE_S = 0.1
COLORS = {"text_color": "#FFE45C", "highlight_color": "#00C2FF", "border_color": "#101010"}
# (request changes, expected error code): refused before any model work.
REFUSALS = (
    ({"template": "no-such-template"}, "UNKNOWN_TEMPLATE"),
    ({"look": "no-such-look"}, "UNKNOWN_LOOK"),
    ({"overrides": {"text_color": "yellow"}}, "INVALID_OVERRIDE"),
    ({"overrides": {"font": "no-such-font"}}, "INVALID_OVERRIDE"),
    ({"input_video": "no-such-video.mp4"}, "INPUT_NOT_FOUND"),
    ({"max_video_seconds": 0.001}, "INPUT_TOO_LONG"),
    ({"schema": "render-request.v0"}, "INVALID_REQUEST"),
    ({"surprise": 1}, "INVALID_REQUEST"),
)


def cases(catalog: dict, only: list[str] | None) -> list[tuple[str, dict]]:
    """(name, request fields) for every render the catalog offers."""
    fonts = [font["id"] for font in catalog["fonts"]]
    planned = []
    for entry in catalog["templates"]:
        template = entry["id"]
        if only and template not in only:
            continue
        planned.append((template, {"template": template}))
        for look in entry["looks"][1:]:
            planned.append((f"{template}--{look}", {"template": template, "look": look}))
        overrides = {control: COLORS.get(control) or fonts[("font", "highlight_font").index(control) % len(fonts)]
                     for control in entry["controls"]}
        if overrides:
            planned.append((f"{template}--overrides", {"template": template, "overrides": overrides}))
    if not only or "normal-subtitle" in only:
        planned.append(("normal-subtitle", {"template": "normal-subtitle"}))
    return planned


def run(video: Path, folder: Path, only: list[str] | None) -> list[dict]:
    from magic_hour_subtitles import api
    from magic_hour_subtitles._0_media.ffmpeg import get_video_info
    catalog = api.template_catalog()
    unavailable = {t["id"]: t["unavailable"]["message"] for t in catalog["templates"] if not t["available"]}
    base = {"schema": "render-request.v1", "input_video": str(video)}
    rows = []
    for name, fields in cases(catalog, only):
        if fields["template"] in unavailable:
            rows.append({"case": name, "passed": False, "detail": f"unavailable: {unavailable[fields['template']]}"})
            continue
        output = folder / f"{name}.mp4"
        result = api.render({**base, "output_video": str(output), **fields})
        problems = []
        if result["status"] != "ok":
            problems.append(f"{result['error']['code']}: {result['error']['message']}")
        else:
            if result["quality"] is not None and not result["quality"]["passed"]:
                problems.append("quality gate failed")
            drift = abs(get_video_info(output).duration - result["video_seconds"])
            if drift > DURATION_TOLERANCE_S:
                problems.append(f"export length differs from the source by {drift:.2f}s")
            if not (result["plan"] and Path(result["plan"]).is_file()):
                problems.append("no sealed plan")
        rows.append({"case": name, "passed": not problems, "detail": "; ".join(problems),
                     "seconds": result["elapsed_seconds"], "words": result["words"], "reused": result["reused"],
                     "warnings": result["warnings"]})
        print(json.dumps(rows[-1]), flush=True)
    valid = {**base, "output_video": str(folder / "refused.mp4"), "template": catalog["templates"][0]["id"]}
    for changes, expected in REFUSALS:
        result = api.render({**valid, **changes})
        code = result["error"]["code"] if result["error"] else result["status"]
        rows.append({"case": f"refuses {json.dumps(changes)}", "passed": code == expected,
                     "detail": "" if code == expected else f"expected {expected}, got {code}"})
    return rows


def table(rows: list[dict]) -> str:
    lines = ["| Case | Result | Seconds | Words | Detail |", "|---|---|---|---|---|"]
    for row in rows:
        lines.append(f"| {row['case']} | {'pass' if row['passed'] else 'FAIL'} | {row.get('seconds', '')} | "
                     f"{row.get('words', '')} | {row['detail'] or '; '.join(row.get('warnings', ()))} |")
    failed = sum(not row["passed"] for row in rows)
    return "\n".join(lines) + f"\n\n{len(rows) - failed} of {len(rows)} passed.\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--video", type=Path, required=True, help="A short clip with speech (and a person, for behind-the-speaker templates).")
    parser.add_argument("--template", action="append", help="Template id (repeatable; default: everything in the catalog and Normal).")
    parser.add_argument("--output", type=Path, help="Result folder (default: benchmarks/generated/<date>/worker-renders).")
    args = parser.parse_args()
    if not args.video.is_file():
        parser.error(f"video not found: {args.video}")
    folder = args.output or REPO_ROOT / "benchmarks" / "generated" / date.today().isoformat() / "worker-renders"
    folder.mkdir(parents=True, exist_ok=True)
    os.environ["MAGIC_HOUR_CACHE_DIR"] = str(folder / "caches")
    os.environ["MAGIC_HOUR_VISION_CACHE_DIR"] = str(folder / "caches" / "vision_analyses")
    rows = run(args.video.resolve(), folder, args.template)
    (folder / "worker-renders.json").write_text(json.dumps({"video": str(args.video), "rows": rows}, indent=2),
                                                encoding="utf-8")
    (folder / "worker-renders.md").write_text(table(rows), encoding="utf-8")
    print(table(rows))
    print(f"Saved in {folder}")
    return 0 if all(row["passed"] for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
