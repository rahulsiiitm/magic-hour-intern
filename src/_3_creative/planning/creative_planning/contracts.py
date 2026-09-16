"""Strict, versioned model contracts. Untrusted output never becomes code or paths."""
from dataclasses import dataclass
import math
import re

from ...._4_layout.caption_composition import CaptionComposition
from ...typography.typography import FONT_REGISTRY

VERSION = "creative-plan-2"
ALLOWED_ZONES = ("bottom-center-safe", "lower-left", "lower-right", "bottom-center", "center", "lower-center")
ANCHORS = ("center", "bottom-center-safe", "LEFT_MIDDLE", "RIGHT_MIDDLE", "CENTER_MIDDLE",
           "middle-left", "middle-right", "middle-center", "lower-left", "lower-center", "lower-right",
           "bottom-left", "bottom-center", "bottom-right", "lower", "bottom")
FORBIDDEN_PRODUCTION_ANCHORS = ("top", "upper", "top-left", "top-center", "top-right",
                                "upper-left", "upper-center", "upper-right", "TOP_CENTER")

STANDARD_ZONE_BOUNDS = {
    "bottom-center-safe": (0.15, 0.70, 0.85, 0.90),
    "lower-left": (0.05, 0.70, 0.50, 0.90),
    "lower-right": (0.50, 0.70, 0.95, 0.90),
    "center": (0.15, 0.40, 0.85, 0.60),
    "lower-center": (0.20, 0.65, 0.80, 0.85),
}


def number(value, low, high):
    if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError("Number outside allowed range")
    return float(value)


def color(value):
    if not isinstance(value, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", value):
        raise ValueError("Invalid color")
    return value.upper()


@dataclass(frozen=True)
class VideoDirection:
    fonts: tuple[str, ...]
    palette: tuple[str, ...]
    mood: str

    @classmethod
    def parse(cls, raw):
        fonts, palette = raw["fonts"], raw["palette"]
        if not isinstance(fonts, (list, tuple)) or not 1 <= len(fonts) <= 3 or len(set(fonts)) != len(fonts):
            raise ValueError("Select one to three unique registered fonts")
        if any(not isinstance(f, str) or f not in FONT_REGISTRY or not FONT_REGISTRY[f].path.is_file() for f in fonts):
            raise ValueError("Unavailable font")
        if not isinstance(palette, (list, tuple)) or not 1 <= len(palette) <= 4:
            raise ValueError("Select one to four palette colors")
        mood = raw["mood"]
        if not isinstance(mood, str) or len(mood) > 160:
            raise ValueError("Invalid mood")
        return cls(tuple(fonts), tuple(color(c) for c in palette), mood)


@dataclass(frozen=True)
class LineTreatment:
    word_start: int
    word_end: int  # Exclusive original-word index.
    primary_font: str
    keyword_font: str
    primary_scale: float
    keyword_scale: float
    primary_color: str
    keyword_color: str
    alignment: str

    @classmethod
    def parse(cls, raw, direction):
        start, end = raw["word_start"], raw["word_end"]
        if type(start) is not int or type(end) is not int or not 0 <= start < end:
            raise ValueError("Invalid contiguous line range")
        for role in ("primary", "keyword"):
            font = raw[role + "_font"]
            if (font not in direction.fonts or font not in FONT_REGISTRY
                    or not FONT_REGISTRY[font].path.is_file()):
                raise ValueError("Unavailable direction font")
            if color(raw[role + "_color"]) not in direction.palette:
                raise ValueError("Color outside video palette")
        if raw["alignment"] not in ("left", "center", "right"):
            raise ValueError("Invalid line alignment")
        return cls(start, end, raw["primary_font"], raw["keyword_font"],
                   number(raw["primary_scale"], .65, 1.5),
                   number(raw["keyword_scale"], .65, 1.8),
                   color(raw["primary_color"]), color(raw["keyword_color"]), raw["alignment"])


@dataclass(frozen=True)
class Treatment:
    caption_id: int
    emphasis: tuple[int, ...]
    lines: tuple[LineTreatment, ...]
    anchor: str
    uppercase: bool
    animation: str
    reason: str
    evidence: tuple[int, ...]
    normalized: bool = False
    normalization_actions: tuple[str, ...] = ()
    role: str = "SUPPORT"

    @classmethod
    def parse(cls, raw, captions, direction, evidence_ids):
        if not isinstance(raw, dict):
            raise ValueError("Treatment must be an object")
        index = raw["caption_id"]
        if type(index) is not int or not 0 <= index < len(captions):
            raise ValueError("Unknown caption ID")
        span = raw["emphasis"]
        if (not isinstance(span, (list, tuple)) or len(span) > 3 or any(type(i) is not int for i in span)
                or (span and (list(span) != list(range(span[0], span[-1] + 1))
                              or span[0] < 0 or span[-1] >= len(captions[index].caption.words)))):
            raise ValueError("Invalid original-word emphasis span")
        rows = raw["lines"]
        if not isinstance(rows, (list, tuple)) or not 1 <= len(rows) <= 2:
            raise ValueError("Expected one or two lines")
        lines = tuple(LineTreatment.parse(row, direction) for row in rows)
        cursor = 0
        for line in lines:
            if line.word_start != cursor:
                raise ValueError("Line coverage has missing, duplicate or reordered words")
            cursor = line.word_end
        if cursor != len(captions[index].caption.words):
            raise ValueError("Line coverage must include every original word exactly once")
        anchor = raw["anchor"]
        if anchor not in ANCHORS or anchor in FORBIDDEN_PRODUCTION_ANCHORS or type(raw["uppercase"]) is not bool:
            raise ValueError("Invalid placement or casing")
        if raw["animation"] not in ("none", "subtle", "emphasis"):
            raise ValueError("Unknown animation preset")
        evidence = raw.get("evidence", [])
        if not isinstance(evidence, (list, tuple)) or any(type(i) is not int or i not in evidence_ids for i in evidence):
            raise ValueError("Unknown visual evidence")
        reason = raw.get("reason", "")
        if not isinstance(reason, str) or len(reason) > 400:
            raise ValueError("Invalid reason")
        normalized = bool(raw.get("_normalized", raw.get("normalized", False)))
        raw_actions = raw.get("_normalization_actions", raw.get("normalization_actions", ()))
        normalization_actions = tuple(str(a) for a in raw_actions) if isinstance(raw_actions, (list, tuple)) else ()

        role_raw = raw.get("role")
        if isinstance(role_raw, str) and role_raw.upper() in ("SUPPORT", "EMPHASIS", "HERO"):
            role = role_raw.upper()
        else:
            k_scale = max((l.keyword_scale for l in lines), default=1.0)
            has_emphasis = bool(span)
            anim = raw.get("animation", "none")
            if k_scale >= 1.25 or (has_emphasis and anim == "emphasis" and k_scale >= 1.2):
                role = "HERO"
            elif has_emphasis or anim in ("emphasis", "subtle") or k_scale > 1.05:
                role = "EMPHASIS"
            else:
                role = "SUPPORT"

        return cls(index, tuple(span), lines, anchor, raw["uppercase"],
                   raw["animation"], reason, tuple(evidence), normalized, normalization_actions, role)


def compute_zone_scores(protected_regions):
    """Compute ranked candidate zones from spatial overlap with protected regions."""
    zones = {}
    for zone_name, (zx0, zy0, zx1, zy1) in STANDARD_ZONE_BOUNDS.items():
        zone_area = max(1e-6, (zx1 - zx0) * (zy1 - zy0))
        max_overlap = 0.0
        for box in protected_regions:
            rx0, ry0, rx1, ry1 = box
            ix0 = max(zx0, rx0)
            iy0 = max(zy0, ry0)
            ix1 = min(zx1, rx1)
            iy1 = min(zy1, ry1)
            if ix1 > ix0 and iy1 > iy0:
                overlap = ((ix1 - ix0) * (iy1 - iy0)) / zone_area
                if overlap > max_overlap:
                    max_overlap = overlap
        if max_overlap <= 0.02:
            score = 0.95
            reason = "clear negative space"
        elif max_overlap <= 0.10:
            score = round(max(0.40, 0.90 - max_overlap * 3.0), 2)
            reason = f"minor subject edge ({round(max_overlap * 100)}% occupancy)"
        else:
            score = round(max(0.05, 1.0 - max_overlap), 2)
            reason = f"occupied by visual subject ({round(max_overlap * 100)}% occupancy)"
        zones[zone_name] = {"score": score, "reason": reason}
    return zones


def parse_observations(raw, samples):
    """Only timestamped, normalized regions tied to frames actually supplied."""
    result = []
    rows = raw.get("observations", [])
    if not isinstance(rows, list) or len(rows) > len(samples):
        raise ValueError("Invalid visual observations")
    seen = set()
    for row in rows:
        index = row["frame_id"]
        if type(index) is not int or not 0 <= index < len(samples) or index in seen:
            raise ValueError("Unknown or duplicate frame")
        seen.add(index)
        description = row["description"]
        if not isinstance(description, str) or len(description) > 600:
            raise ValueError("Invalid visual description")
        if (
            not description.strip()
            or description.strip().startswith(("{", "["))
            or '"frame_id"' in description
            or "SOURCE DATA" in description
            or "observations" in description
        ):
            description = "Video scene visual context"
        elif len(description) > 300:
            description = description[:300].strip()
        row["description"] = description
        regions = row.get("protected_regions", [])
        if not isinstance(regions, list) or len(regions) > 12:
            raise ValueError("Too many visual regions")
        checked = []
        for box in regions:
            if not isinstance(box, list) or len(box) != 4:
                raise ValueError("Invalid region")
            x0, y0, x1, y1 = [number(v, 0, 1) for v in box]
            if x1 <= x0 or y1 <= y0:
                raise ValueError("Empty region")
            checked.append([x0, y0, x1, y1])

        # Parse or compute structured composition zones
        raw_zones = row.get("zones")
        zones = {}
        if isinstance(raw_zones, dict):
            for z_name, z_info in raw_zones.items():
                if not isinstance(z_name, str) or z_name in FORBIDDEN_PRODUCTION_ANCHORS:
                    continue
                clean_name = z_name.lower().replace("_", "-")
                if clean_name not in ALLOWED_ZONES:
                    continue
                if isinstance(z_info, dict):
                    score = float(z_info.get("score", 0.5))
                    score = max(0.0, min(1.0, score))
                    reason = str(z_info.get("reason", "vlm evaluated zone"))[:200]
                    zones[clean_name] = {"score": score, "reason": reason}
        if not zones:
            zones = compute_zone_scores(checked)

        preferred_zones = tuple(sorted(zones.keys(), key=lambda z: zones[z]["score"], reverse=True))

        scene = {k: samples[index][k] for k in ("scene_start", "scene_end") if k in samples[index]}
        result.append(dict(frame_id=index, timestamp=samples[index]["timestamp"], **scene,
                           description=description, protected_regions=checked,
                           zones=zones, preferred_zones=preferred_zones))
    return result
