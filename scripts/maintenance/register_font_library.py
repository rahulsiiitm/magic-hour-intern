"""Discover bundled fonts into a deterministic registry manifest (offline developer tool)."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

from magic_hour_subtitles._3_creative.typography.typography import FONTS_DIR, FONT_REGISTRY


def normalized(value):
    return re.sub(r"[^a-z0-9]", "", value.lower())


# Hand-recorded provenance (licence, source, names) wins over what a file's
# name table claims: a proprietary face shipped beside a LICENSE.txt is not
# Apache-2.0. Kept while the file's sha256 is unchanged.
RECORDED_FIELDS = ("license", "source", "display_name", "glyph_count")


def discover_fonts():
    from fontTools.ttLib import TTFont
    catalog = FONTS_DIR / "catalog.json"
    recorded = ({row["sha256"]: row for row in json.loads(catalog.read_text(encoding="utf-8"))["fonts"]}
                if catalog.is_file() else {})
    families = json.loads((FONTS_DIR / "semantic_metadata.json").read_text(encoding="utf-8"))
    known = {f.path.resolve(): key for key, f in FONT_REGISTRY.items() if key.startswith("library_")}
    rows = []
    keys = set()
    for path in sorted(FONTS_DIR.rglob("*.ttf")):
        relative = path.relative_to(FONTS_DIR)
        family = next((name for name in sorted(families,key=len,reverse=True)
                       if normalized(relative.parts[0]).startswith(normalized(name))), None)
        if family is None:
            raise ValueError(f"Semantic metadata required for {relative}")
        key = known.get(path.resolve()) or "library_" + re.sub(r"[^a-z0-9]+", "_", relative.with_suffix("").as_posix().lower()).strip("_")
        if key in keys:
            raise ValueError(f"Duplicate key: {key}")
        keys.add(key)
        with TTFont(path) as font:
            names = font["name"]
            license_text = names.getDebugName(13) or ""
            license_name = "Apache-2.0" if "Apache" in license_text or (path.parent / "LICENSE.txt").exists() else "OFL-1.1"
            legacy = FONT_REGISTRY.get(key)
            license_path = FONTS_DIR / legacy.license_file if legacy and legacy.license_file else FONTS_DIR / relative.parts[0] / ("LICENSE.txt" if license_name == "Apache-2.0" else "OFL.txt")
            if not license_path.is_file():
                raise ValueError(f"Missing license for {relative}: {license_path}")
            axes = [dict(tag=a.axisTag,minimum=a.minValue,default=a.defaultValue,maximum=a.maxValue)
                    for a in font["fvar"].axes] if "fvar" in font else []
            weight = round(next((a["default"] for a in axes if a["tag"]=="wght"),font["OS/2"].usWeightClass))
            rows.append(dict(key=key,path=relative.as_posix(),family=family,
                display_name=names.getDebugName(4) or path.stem,
                weight=weight,italic=bool(font["head"].macStyle & 2),axes=axes,
                glyph_count=len(font.getBestCmap() or {}),
                license=license_name,license_file=license_path.relative_to(FONTS_DIR).as_posix(),
                source=names.getDebugName(11) or "User-supplied bundled font library",
                sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
            previous = recorded.get(rows[-1]["sha256"])
            if previous is not None and previous["path"] == rows[-1]["path"]:
                rows[-1].update({field: previous[field] for field in RECORDED_FIELDS if field in previous})
    return dict(version=1,fonts=rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=discover_fonts()
    target=FONTS_DIR / "catalog.json"
    encoded=json.dumps(data,indent=2,ensure_ascii=False)+"\n"
    if args.check:
        if not target.is_file() or target.read_text(encoding="utf-8") != encoded:
            raise SystemExit("Font catalog is stale; run python -m scripts.maintenance.register_font_library")
    else:
        target.write_text(encoded,encoding="utf-8")
        sources=FONTS_DIR / "SOURCES.md"
        marker="\n## Discovered library catalog\n"
        original=sources.read_text(encoding="utf-8").split(marker)[0]
        table="\nAll imported faces below were supplied in the local library. Font metadata and licenses are read from their bundled files. Semantic guidance is editorial, not an automatic styling rule. Variable faces render at default axes.\n\n| Registry key | File | License |\n|---|---|---|\n"
        table += "".join(f"| `{r['key']}` | `{r['path']}` | {r['license']} |\n" for r in data['fonts'])
        sources.write_text(original+marker+table,encoding="utf-8")
    print(f"Validated {len(data['fonts'])} font files")


if __name__ == "__main__":
    main()
