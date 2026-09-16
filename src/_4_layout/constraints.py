"""Neutral constraints contract for Layer 4 layout resolution.

Separates Layer 4 from raw Layer 1/2 representations. Layer 4 consumes only
neutral geometric bounds, avoidance zones, and configurable formatting limits.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Sequence

from .geometry import Rect


class AvoidanceSeverity(str, Enum):
    """Classification of obstacle avoidance strictness."""
    HARD = "hard"  # Absolute violation; text cannot intersect (faces, heads, eyes)
    SOFT = "soft"  # Editorial penalty; text may gently overlap if no clean space exists (products, clutter)


@dataclass(frozen=True)
class AvoidanceZone:
    """A 2D spatial obstacle defined in video coordinates."""
    bounds: Rect
    severity: AvoidanceSeverity = AvoidanceSeverity.SOFT
    label: str = ""
    penalty_weight: float = 1.0

    @property
    def is_hard(self) -> bool:
        return self.severity == AvoidanceSeverity.HARD

    @property
    def is_soft(self) -> bool:
        return self.severity == AvoidanceSeverity.SOFT


@dataclass(frozen=True)
class LayoutConstraints:
    """Neutral contract specifying geometric limits and obstacle zones for a layout pass."""
    video_width: int
    video_height: int
    safe_area: Rect
    avoidance_zones: tuple[AvoidanceZone, ...] = ()
    min_scale: float = 0.8
    max_scale: float = 1.3
    target_scale: float = 1.0
    max_lines: int = 2
    max_line_width: int | None = None
    line_gap_multiplier: float = 1.0
    candidate_anchors: tuple[str, ...] = ("bottom-center-safe", "lower-center", "lower-left", "lower-right")

    @classmethod
    def from_dimensions(
        cls,
        video_width: int,
        video_height: int,
        margin_x: float = 0.08,
        margin_top: float = 0.10,
        margin_bottom: float = 0.12,
        avoidance_zones: Sequence[AvoidanceZone] = (),
        min_scale: float = 0.8,
        max_scale: float = 1.3,
        max_lines: int = 2,
        line_gap_multiplier: float = 1.0,
        candidate_anchors: Sequence[str] = ("bottom-center-safe", "lower-center", "lower-left", "lower-right"),
    ) -> LayoutConstraints:
        """Construct standard safe-area bounds from video dimensions."""
        safe_x = video_width * margin_x
        safe_y = video_height * margin_top
        safe_w = video_width * (1.0 - 2.0 * margin_x)
        safe_h = video_height * (1.0 - margin_top - margin_bottom)
        safe_area = Rect(x=safe_x, y=safe_y, width=safe_w, height=safe_h)
        return cls(
            video_width=video_width,
            video_height=video_height,
            safe_area=safe_area,
            avoidance_zones=tuple(avoidance_zones),
            min_scale=min_scale,
            max_scale=max_scale,
            max_lines=max_lines,
            line_gap_multiplier=line_gap_multiplier,
            candidate_anchors=tuple(candidate_anchors),
        )

    def evaluate_box(self, text_box: Rect) -> tuple[bool, float, list[str]]:
        """Evaluate a candidate text box against all constraints.
        
        Returns:
            (is_valid, penalty_score, issues)
            - is_valid: False if intersecting any HARD zone or completely outside safe area.
            - penalty_score: numeric cost (0.0 = perfect; higher = worse).
            - issues: human-readable notes regarding overlaps or adjustments.
        """
        issues: list[str] = []
        penalty: float = 0.0

        # Safe area check
        if not self.safe_area.intersects(text_box):
            issues.append("text box completely outside safe area")
            return False, float("inf"), issues

        # Check avoidance zones
        for zone in self.avoidance_zones:
            inter_area = text_box.intersection_area(zone.bounds)
            if inter_area > 0.0:
                if zone.is_hard:
                    issues.append(f"hard avoidance violation with {zone.label or 'obstacle'}")
                    return False, float("inf"), issues
                else:
                    # Soft avoidance (e.g. product): apply penalty proportional to overlap fraction
                    overlap_ratio = inter_area / max(1.0, text_box.area)
                    added_penalty = overlap_ratio * zone.penalty_weight * 100.0
                    penalty += added_penalty
                    issues.append(f"soft overlap with {zone.label or 'obstacle'} (penalty={added_penalty:.1f})")

        return True, penalty, issues
