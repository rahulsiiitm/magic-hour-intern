"""Strict, versioned model contracts. Untrusted output never becomes code or paths."""
from dataclasses import dataclass
import math
import re

from ..caption_composition import CaptionComposition
from ..typography import FONT_REGISTRY

VERSION = "creative-plan-1"
ANCHORS = ("center", "bottom-center-safe", "LEFT_MIDDLE", "RIGHT_MIDDLE", "CENTER_MIDDLE",
           "middle-left", "middle-right", "middle-center", "lower-left", "lower-center", "lower-right",
           "bottom-left", "bottom-center", "bottom-right", "lower", "bottom")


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
class Treatment:
    caption_id: int
    emphasis: tuple[int, ...]
    body_font: str
    accent_font: str
    body_color: str
    accent_color: str
    scale: float
    composition: str
    anchor: str
    uppercase: bool
    animation: str
    reason: str
    evidence: tuple[int, ...]

    @classmethod
    def parse(cls, raw, captions, direction, evidence_ids):
        index = raw["caption_id"]
        if type(index) is not int or not 0 <= index < len(captions):
            raise ValueError("Unknown caption ID")
        span = raw["emphasis"]
        if (not isinstance(span, list) or len(span) > 3 or any(type(i) is not int for i in span)
                or (span and (span != list(range(span[0], span[-1] + 1))
                              or span[0] < 0 or span[-1] >= len(captions[index].caption.words)))):
            raise ValueError("Invalid original-word emphasis span")
        for field in ("body_font", "accent_font"):
            if raw[field] not in direction.fonts:
                raise ValueError("Font outside video direction")
        for field in ("body_color", "accent_color"):
            if color(raw[field]) not in direction.palette:
                raise ValueError("Color outside video palette")
        composition = CaptionComposition(raw["composition"]).value
        if raw["anchor"] not in ANCHORS or type(raw["uppercase"]) is not bool:
            raise ValueError("Invalid placement or casing")
        if raw["animation"] not in ("none", "subtle", "emphasis"):
            raise ValueError("Unknown animation preset")
        evidence = raw.get("evidence", [])
        if not isinstance(evidence, list) or any(type(i) is not int or i not in evidence_ids for i in evidence):
            raise ValueError("Unknown visual evidence")
        reason = raw.get("reason", "")
        if not isinstance(reason, str) or len(reason) > 400:
            raise ValueError("Invalid reason")
        return cls(index, tuple(span), raw["body_font"], raw["accent_font"], color(raw["body_color"]),
                   color(raw["accent_color"]), number(raw["scale"], 1, 2), composition,
                   raw["anchor"], raw["uppercase"], raw["animation"], reason, tuple(evidence))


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
        result.append(dict(frame_id=index, timestamp=samples[index]["timestamp"],
                           description=description, protected_regions=checked))
    return result
