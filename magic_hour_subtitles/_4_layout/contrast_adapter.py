"""Post-layout contrast and readability adaptation boundary (Layer 4 Layout).

Executes only AFTER final caption geometry exists.
Evaluates local background readability and contrast without altering caption
placement, anchors, line breaking, or the video-wide creative palette.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence, TYPE_CHECKING

from magic_hour_subtitles.core.models import StyleConfig

if TYPE_CHECKING:
    from magic_hour_subtitles._3_creative.style.visual_style_plan import VisualStylePlan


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
    adaptation_tier: int = 0
    measured_background_luma: float | None = None
    measured_background_variance: float | None = None
    wcag_contrast_ratio: float | None = None
    provenance: str = "visual_style_plan"


class ContrastSafetyAdapter:
    """Post-layout contrast safety and local readability adaptation.

    Follows the deterministic minimal-intervention ladder:
    Tier 0: Normal background (L < 165) -> baseline styling
    Tier 1: Moderately bright / cluttered (165 <= L < 195) -> shadow strengthening
    Tier 2: High brightness (195 <= L < 225) -> optical edge & core glow strengthening
    Tier 3: Extreme bright / blown out (L >= 225) -> subtle backing reinforcement
    """

    def __init__(
        self,
        plan: Any = None,
        analysis_bundle: Any = None,
        analyses: Sequence[Any] | None = None,
        video_size: tuple[int, int] = (1920, 1080),
    ) -> None:
        self.plan = plan
        self.analysis_bundle = analysis_bundle
        self.analyses = analyses or (analysis_bundle.frames if analysis_bundle and hasattr(analysis_bundle, "frames") else None)
        self.video_size = video_size

    def measure_background_luminance(
        self,
        gray_map: Any,
        bbox: tuple[int, int, int, int],
        map_size: tuple[int, int] = (160, 90),
        video_size: tuple[int, int] = (1920, 1080),
    ) -> tuple[float, float]:
        """Compute mean luminance and variance for a caption bounding box on gray_map.

        Zero-decode WCAG-informed signal helper.
        """
        if gray_map is None:
            return 128.0, 0.0

        try:
            import numpy as np

            if not isinstance(gray_map, np.ndarray) or gray_map.size == 0:
                return 128.0, 0.0

            vw, vh = video_size if video_size[0] > 0 else (1920, 1080)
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

        # Extract baseline parameters from plan or base_style
        if plan is not None:
            font_color = plan.palette.primary
            highlight_color = plan.palette.accent
            shadow_offset = plan.shadow.offset_x
            shadow_blur = plan.shadow.blur_radius
            shadow_alpha = plan.shadow.color_rgba[3]
            shadow_color = f"#{plan.shadow.color_rgba[0]:02x}{plan.shadow.color_rgba[1]:02x}{plan.shadow.color_rgba[2]:02x}"
            white_glow_enabled = plan.backing.white_glow_enabled
            white_glow_alpha = plan.backing.white_glow_alpha
            white_glow_highlight_alpha = plan.backing.white_glow_highlight_alpha
            black_glow_enabled = plan.backing.black_glow_enabled
            black_glow_alpha = plan.backing.black_glow_alpha
            optical_core_glow_enabled = (plan.edge.treatment == "optical_core_glow")
            optical_core_glow_alpha = plan.edge.core_alpha
            backplate_enabled = plan.backing.backplate_enabled
            backplate_color = plan.backing.backplate_color
            backplate_alpha = plan.backing.backplate_alpha
        else:
            font_color = base_style.font_color
            highlight_color = base_style.highlight_color
            shadow_offset = base_style.shadow_offset
            shadow_blur = base_style.shadow_blur
            shadow_alpha = base_style.shadow_alpha
            shadow_color = base_style.shadow_color
            white_glow_enabled = bool(base_style.white_glow_enabled)
            white_glow_alpha = base_style.white_glow_alpha
            white_glow_highlight_alpha = base_style.white_glow_highlight_alpha
            black_glow_enabled = getattr(base_style, "black_glow_enabled", True)
            black_glow_alpha = getattr(base_style, "black_glow_alpha", 215)
            optical_core_glow_enabled = getattr(base_style, "optical_core_glow_enabled", True)
            optical_core_glow_alpha = getattr(base_style, "optical_core_glow_alpha", 220)
            backplate_enabled = bool(base_style.backplate_enabled)
            backplate_color = base_style.backplate_color
            backplate_alpha = base_style.backplate_alpha

        # Measure background luminance over caption duration if analyses are available
        mean_luma = 50.0
        var_luma = 0.0
        worst_luma = 50.0
        tier = 0

        if self.analyses:
            import numpy as np
            start_t = geometry.start_time - 0.05
            end_t = geometry.end_time + 0.05
            matching_frames = [
                f for f in self.analyses
                if start_t <= f.timestamp <= end_t and getattr(f, "gray_map", None) is not None
            ]
            if matching_frames:
                frame_lumas: list[float] = []
                frame_stds: list[float] = []
                for f in matching_frames:
                    luma, std = self.measure_background_luminance(
                        f.gray_map,
                        geometry.rectangle,
                        (f.map_width, f.map_height),
                        self.video_size,
                    )
                    frame_lumas.append(luma)
                    frame_stds.append(std)

                mean_luma = float(np.median(frame_lumas))
                worst_luma = float(np.max(frame_lumas))
                var_luma = float(np.median(frame_stds))

        # Estimated WCAG-informed relative luminance contrast ratio
        bg_rel_luma = (mean_luma / 255.0) ** 2.2
        wcag_ratio = (1.0 + 0.05) / (bg_rel_luma + 0.05)

        # ContrastPolicy enforcement
        policy = getattr(plan, "contrast_policy", None)
        allow_shadow = policy.allow_shadow_strengthening if policy is not None else True
        allow_edge = policy.allow_edge_strengthening if policy is not None else True
        allow_backing = policy.allow_backing if policy is not None else False
        target_ratio = policy.target_contrast_ratio if policy is not None else 4.5

        # If WCAG contrast ratio already satisfies or exceeds target_contrast_ratio,
        # text has sufficient contrast and no adaptation is needed.
        if wcag_ratio >= target_ratio:
            tier = 0
        elif mean_luma >= 225.0 or worst_luma >= 245.0:
            # Extreme bright / washed out background
            if allow_backing:
                tier = 3
                backplate_enabled = True
                backplate_color = "#000000"
                backplate_alpha = max(backplate_alpha, 125)
                if allow_edge:
                    black_glow_alpha = min(255, black_glow_alpha + 30)
                    optical_core_glow_alpha = min(255, optical_core_glow_alpha + 30)
            elif allow_edge:
                # Backplate disallowed by policy; fall back to Tier 2 edge strengthening
                tier = 2
                optical_core_glow_alpha = min(255, max(optical_core_glow_alpha, 245))
                black_glow_alpha = min(255, max(black_glow_alpha, 240))
                if allow_shadow:
                    shadow_alpha = min(255, max(shadow_alpha, 200))
            elif allow_shadow:
                # Edge disallowed; fall back to Tier 1 shadow strengthening
                tier = 1
                shadow_alpha = min(255, max(shadow_alpha, 205))
                shadow_offset = shadow_offset + 1
                shadow_blur = round(shadow_blur * 1.25, 2)
            else:
                tier = 0
        elif mean_luma >= 195.0:
            # High brightness
            if allow_edge:
                tier = 2
                optical_core_glow_alpha = min(255, max(optical_core_glow_alpha, 245))
                black_glow_alpha = min(255, max(black_glow_alpha, 240))
                if allow_shadow:
                    shadow_alpha = min(255, max(shadow_alpha, 200))
            elif allow_shadow:
                # Edge disallowed; fall back to Tier 1 shadow strengthening
                tier = 1
                shadow_alpha = min(255, max(shadow_alpha, 205))
                shadow_offset = shadow_offset + 1
                shadow_blur = round(shadow_blur * 1.25, 2)
            else:
                tier = 0
        elif mean_luma >= 165.0 or (mean_luma >= 135.0 and var_luma >= 45.0):
            # Moderate brightness / high clutter
            if allow_shadow:
                tier = 1
                shadow_alpha = min(255, max(shadow_alpha, 205))
                shadow_offset = shadow_offset + 1
                shadow_blur = round(shadow_blur * 1.25, 2)
            else:
                tier = 0
        else:
            tier = 0

        provenance = (
            f"contrast_safety:tier_{tier}"
            if tier > 0
            else "visual_style_plan"
        )

        return ResolvedCaptionStyle(
            font_color=font_color,
            highlight_color=highlight_color,
            shadow_offset=shadow_offset,
            shadow_blur=shadow_blur,
            shadow_alpha=shadow_alpha,
            shadow_color=shadow_color,
            white_glow_enabled=white_glow_enabled,
            white_glow_alpha=white_glow_alpha,
            white_glow_highlight_alpha=white_glow_highlight_alpha,
            black_glow_enabled=black_glow_enabled,
            black_glow_alpha=black_glow_alpha,
            optical_core_glow_enabled=optical_core_glow_enabled,
            optical_core_glow_alpha=optical_core_glow_alpha,
            backplate_enabled=backplate_enabled,
            backplate_color=backplate_color,
            backplate_alpha=backplate_alpha,
            adaptation_tier=tier,
            measured_background_luma=round(mean_luma, 2),
            measured_background_variance=round(var_luma, 2),
            wcag_contrast_ratio=round(wcag_ratio, 2),
            provenance=provenance,
        )

    def adapt_caption_style(
        self,
        base_style: StyleConfig,
        geometry: CaptionGeometryContext,
    ) -> StyleConfig:
        """Apply resolved post-layout readability adaptations to StyleConfig."""
        resolved = self.resolve_caption_style(base_style, geometry)
        from dataclasses import replace

        return replace(
            base_style,
            shadow_offset=resolved.shadow_offset,
            shadow_blur=resolved.shadow_blur,
            shadow_alpha=resolved.shadow_alpha,
            shadow_color=resolved.shadow_color,
            white_glow_enabled=resolved.white_glow_enabled,
            white_glow_alpha=resolved.white_glow_alpha,
            white_glow_highlight_alpha=resolved.white_glow_highlight_alpha,
            black_glow_enabled=resolved.black_glow_enabled,
            black_glow_alpha=resolved.black_glow_alpha,
            optical_core_glow_enabled=resolved.optical_core_glow_enabled,
            optical_core_glow_alpha=resolved.optical_core_glow_alpha,
            backplate_enabled=resolved.backplate_enabled,
            backplate_color=resolved.backplate_color,
            backplate_alpha=resolved.backplate_alpha,
        )
