"""Post-layout contrast and readability adaptation boundary (Layer 4 Layout).

Executes only AFTER final caption geometry exists.
Evaluates local background readability and contrast without altering caption
placement, anchors, line breaking, or the video-wide creative palette.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, TYPE_CHECKING

from src.core.models import StyleConfig

if TYPE_CHECKING:
    from src._3_creative.style.visual_style_plan import VisualStylePlan


@dataclass(frozen=True)
class CaptionGeometryContext:
    """Exact spatial geometry and timing for one caption block."""

    rectangle: tuple[int, int, int, int]  # (x, y, width, height) in video space
    start_time: float
    end_time: float
    scene_cuts: tuple[float, ...] = ()


@dataclass(frozen=True)
class ResolvedCaptionStyle:
    """Post-layout resolved visual styling directives for one caption display interval."""

    font_color: str
    highlight_color: str
    shadow_offset: int
    shadow_blur: float
    shadow_alpha: int
    shadow_color: str
    white_glow_enabled: bool
    white_glow_alpha: int
    white_glow_highlight_alpha: int
    black_glow_enabled: bool
    black_glow_alpha: int
    optical_core_glow_enabled: bool
    optical_core_glow_alpha: int
    backplate_enabled: bool
    backplate_color: str
    backplate_alpha: int
    measured_background_luma: float | None = None
    measured_background_variance: float | None = None
    wcag_contrast_ratio: float | None = None
    provenance: str = "visual_style_plan"


class ContrastSafetyAdapter:
    """Scaffold for post-layout contrast safety and local readability adaptation.

    In Stage 2, establishes the clean architectural dependency direction:
    Layer 3 (VisualStylePlan) -> Layer 4 (Geometry) -> ContrastSafetyAdapter -> ResolvedCaptionStyle -> Layer 5 (Renderer).
    Produces visually equivalent styling without aggressive dynamic mutation.
    """

    def __init__(
        self,
        plan: Any = None,
        analysis_bundle: Any = None,
    ) -> None:
        self.plan = plan
        self.analysis_bundle = analysis_bundle

    def measure_background_luminance(
        self,
        gray_map: Any,
        bbox: tuple[int, int, int, int],
        map_size: tuple[int, int] = (160, 90),
        video_size: tuple[int, int] = (1920, 1080),
    ) -> tuple[float, float]:
        """Compute mean luminance and variance for a caption bounding box on gray_map.

        Zero-decode WCAG-informed signal helper available for Stage 3 adaptation.
        """
        if gray_map is None:
            return 128.0, 0.0

        try:
            import numpy as np

            if not isinstance(gray_map, np.ndarray) or gray_map.size == 0:
                return 128.0, 0.0

            vx, vy, vw, vh = video_size
            if vw <= 0 or vh <= 0:
                return float(gray_map.mean()), float(gray_map.std())

            mw, mh = map_size
            bx, by, bw, bh = bbox

            # Map video coordinates to gray_map coordinates
            x1 = max(0, min(mw - 1, int(round(bx * mw / vw))))
            y1 = max(0, min(mh - 1, int(round(by * mh / vh))))
            x2 = max(x1 + 1, min(mw, int(round((bx + bw) * mw / vw))))
            y2 = max(y1 + 1, min(mh, int(round((by + bh) * mh / vh))))

            crop = gray_map[y1:y2, x1:x2]
            if crop.size == 0:
                return float(gray_map.mean()), float(gray_map.std())

            return float(crop.mean()), float(crop.std())
        except Exception:
            return 128.0, 0.0

    def resolve_caption_style(
        self,
        base_style: StyleConfig,
        geometry: CaptionGeometryContext,
    ) -> ResolvedCaptionStyle:
        """Resolve concrete post-layout styling directives for one caption interval."""
        plan = self.plan
        if plan is None:
            return ResolvedCaptionStyle(
                font_color=base_style.font_color,
                highlight_color=base_style.highlight_color,
                shadow_offset=base_style.shadow_offset,
                shadow_blur=base_style.shadow_blur,
                shadow_alpha=base_style.shadow_alpha,
                shadow_color=base_style.shadow_color,
                white_glow_enabled=bool(base_style.white_glow_enabled),
                white_glow_alpha=base_style.white_glow_alpha,
                white_glow_highlight_alpha=base_style.white_glow_highlight_alpha,
                black_glow_enabled=getattr(base_style, "black_glow_enabled", True),
                black_glow_alpha=getattr(base_style, "black_glow_alpha", 215),
                optical_core_glow_enabled=getattr(base_style, "optical_core_glow_enabled", True),
                optical_core_glow_alpha=getattr(base_style, "optical_core_glow_alpha", 220),
                backplate_enabled=bool(base_style.backplate_enabled),
                backplate_color=base_style.backplate_color,
                backplate_alpha=base_style.backplate_alpha,
                provenance="base_style_fallback",
            )

        return ResolvedCaptionStyle(
            font_color=plan.palette.primary,
            highlight_color=plan.palette.accent,
            shadow_offset=plan.shadow.offset_x,
            shadow_blur=plan.shadow.blur_radius,
            shadow_alpha=plan.shadow.color_rgba[3],
            shadow_color=f"#{plan.shadow.color_rgba[0]:02x}{plan.shadow.color_rgba[1]:02x}{plan.shadow.color_rgba[2]:02x}",
            white_glow_enabled=plan.backing.white_glow_enabled,
            white_glow_alpha=plan.backing.white_glow_alpha,
            white_glow_highlight_alpha=plan.backing.white_glow_highlight_alpha,
            black_glow_enabled=plan.backing.black_glow_enabled,
            black_glow_alpha=plan.backing.black_glow_alpha,
            optical_core_glow_enabled=(plan.edge.treatment == "optical_core_glow"),
            optical_core_glow_alpha=plan.edge.core_alpha,
            backplate_enabled=plan.backing.backplate_enabled,
            backplate_color=plan.backing.backplate_color,
            backplate_alpha=plan.backing.backplate_alpha,
            provenance="visual_style_plan",
        )

    def adapt_caption_style(
        self,
        base_style: StyleConfig,
        geometry: CaptionGeometryContext,
    ) -> StyleConfig:
        """In Stage 2: Return base_style configured with explicit visual style directives.

        Maintains exact visual equivalence with existing production rendering.
        """
        if self.plan is None:
            return base_style

        # In Stage 2, preserves explicit VisualStylePlan parameters without dynamic overrides
        return base_style
