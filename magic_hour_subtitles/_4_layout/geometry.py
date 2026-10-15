"""Geometry primitives and spatial constants for Layer 4."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence


def is_portrait(video) -> bool:
    """Taller than wide (``VideoInfo``)."""
    return video.height > video.width


# Vertical position anchors as fractions of video height
BOTTOM_CENTER_SAFE = "bottom-center-safe"
BOTTOM_CENTER_SAFE_ANCHOR_Y = 0.84
MIDDLE_CENTER_SAFE = "middle-center-safe"
MIDDLE_CENTER_SAFE_ANCHOR_Y = 0.50
LEFT_MIDDLE = "LEFT_MIDDLE"
RIGHT_MIDDLE = "RIGHT_MIDDLE"
CENTER_MIDDLE = "CENTER_MIDDLE"

# Legacy or candidate anchor vocabulary
POSITION_ANCHORS: dict[str, float] = {
    "top": 0.10,
    "upper": 0.25,
    "center": 0.50,
    "lower": 0.75,
    "bottom": 0.90,
    BOTTOM_CENTER_SAFE: BOTTOM_CENTER_SAFE_ANCHOR_Y,
    MIDDLE_CENTER_SAFE: MIDDLE_CENTER_SAFE_ANCHOR_Y,
    LEFT_MIDDLE: 0.50,
    RIGHT_MIDDLE: 0.50,
    CENTER_MIDDLE: 0.50,
}

# Production forbidden anchors (cannot reach production placement)
FORBIDDEN_PRODUCTION_ANCHORS = frozenset({"top", "upper"})


@dataclass(frozen=True)
class Point:
    x: float
    y: float


@dataclass(frozen=True)
class Rect:
    x: float
    y: float
    width: float
    height: float

    @property
    def left(self) -> float:
        return self.x

    @property
    def top(self) -> float:
        return self.y

    @property
    def right(self) -> float:
        return self.x + self.width

    @property
    def bottom(self) -> float:
        return self.y + self.height

    @property
    def center_x(self) -> float:
        return self.x + self.width / 2.0

    @property
    def center_y(self) -> float:
        return self.y + self.height / 2.0

    @property
    def area(self) -> float:
        return max(0.0, self.width) * max(0.0, self.height)

    def intersects(self, other: Rect, tolerance: float = 0.0) -> bool:
        """Check if two rectangles intersect, with optional boundary tolerance."""
        if (
            self.right <= other.left + tolerance
            or other.right <= self.left + tolerance
            or self.bottom <= other.top + tolerance
            or other.bottom <= self.top + tolerance
        ):
            return False
        return True

    def intersection_area(self, other: Rect) -> float:
        """Compute the area of intersection between two rectangles."""
        inter_left = max(self.left, other.left)
        inter_top = max(self.top, other.top)
        inter_right = min(self.right, other.right)
        inter_bottom = min(self.bottom, other.bottom)

        if inter_right <= inter_left or inter_bottom <= inter_top:
            return 0.0
        return (inter_right - inter_left) * (inter_bottom - inter_top)


def within_tolerance(val1: float, val2: float, tol: float = 1.0) -> bool:
    """Verify numeric geometry within a small tolerance rather than strict equality."""
    return abs(val1 - val2) <= tol


def rects_approx_equal(r1: Rect, r2: Rect, tol: float = 1.0) -> bool:
    """Compare two Rect objects with a tolerance on all components."""
    return (
        within_tolerance(r1.x, r2.x, tol)
        and within_tolerance(r1.y, r2.y, tol)
        and within_tolerance(r1.width, r2.width, tol)
        and within_tolerance(r1.height, r2.height, tol)
    )


def is_forbidden_anchor(anchor_name: str) -> bool:
    """Check whether an anchor is forbidden in production candidate generation."""
    normalized = anchor_name.strip().lower()
    return normalized in FORBIDDEN_PRODUCTION_ANCHORS or normalized.startswith("top") or normalized.startswith("upper")


def resolve_anchor_y(
    anchor_name: str,
    enforce_production_rules: bool = True,
) -> tuple[float, str | None]:
    """Resolve vertical anchor fraction with explicit fallback reason for forbidden anchors.
    
    Returns:
        (resolved_y_fraction, fallback_reason)
        fallback_reason is None if the anchor is valid and used directly.
    """
    normalized = anchor_name.strip().lower()
    if enforce_production_rules and is_forbidden_anchor(anchor_name):
        return BOTTOM_CENTER_SAFE_ANCHOR_Y, f"forbidden_anchor_{normalized}"

    if normalized in POSITION_ANCHORS:
        return POSITION_ANCHORS[normalized], None

    for key, val in POSITION_ANCHORS.items():
        if key.lower() == normalized:
            return val, None

    # Unknown anchor falls back to safe anchor with reason
    return BOTTOM_CENTER_SAFE_ANCHOR_Y, f"unknown_anchor_{anchor_name}"
