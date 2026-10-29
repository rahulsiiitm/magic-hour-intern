"""Authoritative tests for ContrastPolicy enforcement in ContrastSafetyAdapter."""
from dataclasses import replace
import numpy as np
import pytest
from magic_hour_subtitles.core.contracts import CaptionStyleMode

from magic_hour_subtitles.core.models import (
    FrameAnalysis,
    StyleConfig,
    VideoInfo,
)
from magic_hour_subtitles._3_creative.style.visual_style_plan import (
    ContrastPolicy,
    resolve_visual_style_plan,
)
from magic_hour_subtitles._4_layout.contrast_adapter import (
    CaptionGeometryContext,
    ContrastSafetyAdapter,
)


def _make_dummy_frame(timestamp: float, luma_val: int) -> FrameAnalysis:
    gray = np.full((90, 160), luma_val, dtype=np.uint8)
    return FrameAnalysis(
        timestamp=timestamp,
        frame_index=int(timestamp * 30),
        map_width=160,
        map_height=90,
        person_map=None,
        clutter_map=None,
        motion_map=None,
        gray_map=gray,
    )


def test_allow_shadow_strengthening_false_prevents_tier_1_mutation():
    video = VideoInfo(1920, 1080, 30.0, 5.0)
    base_plan = resolve_visual_style_plan(video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC))
    base_style = StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC, font_size=50, shadow_alpha=150, shadow_offset=3, shadow_blur=3.0)
    geom = CaptionGeometryContext(rectangle=(200, 800, 600, 100), start_time=1.0, end_time=2.0)

    # Frame with luma = 175 (Tier 1 range: 165 <= L < 195)
    frames = [_make_dummy_frame(1.5, 175)]

    # 1. With allow_shadow_strengthening=True: Tier 1 mutation occurs
    policy_allowed = replace(base_plan.contrast_policy, allow_shadow_strengthening=True)
    plan_allowed = replace(base_plan, contrast_policy=policy_allowed)
    adapter_allowed = ContrastSafetyAdapter(plan_allowed, analyses=frames, video_size=(1920, 1080))
    resolved_allowed = adapter_allowed.resolve_caption_style(base_style, geom)
    assert resolved_allowed.adaptation_tier == 1
    assert resolved_allowed.shadow_alpha == 205
    assert resolved_allowed.shadow_offset == plan_allowed.shadow.offset_x + 1

    # 2. With allow_shadow_strengthening=False: Tier 1 mutation is PREVENTED
    policy_forbidden = replace(base_plan.contrast_policy, allow_shadow_strengthening=False)
    plan_forbidden = replace(base_plan, contrast_policy=policy_forbidden)
    adapter_forbidden = ContrastSafetyAdapter(plan_forbidden, analyses=frames, video_size=(1920, 1080))
    resolved_forbidden = adapter_forbidden.resolve_caption_style(base_style, geom)
    assert resolved_forbidden.adaptation_tier == 0
    assert resolved_forbidden.shadow_alpha == base_plan.shadow.color_rgba[3]
    assert resolved_forbidden.shadow_offset == base_plan.shadow.offset_x
    assert resolved_forbidden.shadow_blur == base_plan.shadow.blur_radius


def test_allow_edge_strengthening_false_prevents_tier_2_mutation():
    video = VideoInfo(1920, 1080, 30.0, 5.0)
    base_plan = resolve_visual_style_plan(video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC))
    base_style = StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC, font_size=50, optical_core_glow_alpha=200, black_glow_alpha=180)
    geom = CaptionGeometryContext(rectangle=(200, 800, 600, 100), start_time=1.0, end_time=2.0)

    # Frame with luma = 210 (Tier 2 range: 195 <= L < 225)
    frames = [_make_dummy_frame(1.5, 210)]

    # 1. With allow_edge_strengthening=True: Tier 2 edge mutation occurs
    policy_allowed = replace(base_plan.contrast_policy, allow_edge_strengthening=True)
    plan_allowed = replace(base_plan, contrast_policy=policy_allowed)
    adapter_allowed = ContrastSafetyAdapter(plan_allowed, analyses=frames, video_size=(1920, 1080))
    resolved_allowed = adapter_allowed.resolve_caption_style(base_style, geom)
    assert resolved_allowed.adaptation_tier == 2
    assert resolved_allowed.optical_core_glow_alpha == 245
    assert resolved_allowed.black_glow_alpha == 240

    # 2. With allow_edge_strengthening=False: Tier 2 edge mutation is PREVENTED
    policy_forbidden = replace(base_plan.contrast_policy, allow_edge_strengthening=False, allow_shadow_strengthening=True)
    plan_forbidden = replace(base_plan, contrast_policy=policy_forbidden)
    adapter_forbidden = ContrastSafetyAdapter(plan_forbidden, analyses=frames, video_size=(1920, 1080))
    resolved_forbidden = adapter_forbidden.resolve_caption_style(base_style, geom)
    # Edge glow remains unmutated (preserved at baseline)
    assert resolved_forbidden.optical_core_glow_alpha == base_plan.edge.core_alpha
    assert resolved_forbidden.black_glow_alpha == base_plan.backing.black_glow_alpha
    # Falls back to Tier 1 shadow strengthening
    assert resolved_forbidden.adaptation_tier == 1

    # 3. With BOTH edge and shadow forbidden: Tier 0 (completely unmutated)
    policy_all_forbidden = replace(base_plan.contrast_policy, allow_edge_strengthening=False, allow_shadow_strengthening=False)
    plan_all_forbidden = replace(base_plan, contrast_policy=policy_all_forbidden)
    adapter_all_forbidden = ContrastSafetyAdapter(plan_all_forbidden, analyses=frames, video_size=(1920, 1080))
    resolved_all_forbidden = adapter_all_forbidden.resolve_caption_style(base_style, geom)
    assert resolved_all_forbidden.adaptation_tier == 0


def test_allow_backing_true_activates_tier_3_backplate_on_extreme_bright():
    """Production decision: allow_backing=True — Tier 3 backplate activates on extreme bright bg."""
    video = VideoInfo(1920, 1080, 30.0, 5.0)
    base_plan = resolve_visual_style_plan(video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC))
    base_style = StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC, font_size=50, backplate_enabled=False)
    geom = CaptionGeometryContext(rectangle=(200, 800, 600, 100), start_time=1.0, end_time=2.0)

    # Frame with luma = 235 (Tier 3 range: L >= 225)
    frames = [_make_dummy_frame(1.5, 235)]

    # 1. Default V3 policy (allow_backing=True): Tier 3 backplate ACTIVATES
    assert base_plan.contrast_policy.allow_backing is True
    adapter_default = ContrastSafetyAdapter(base_plan, analyses=frames, video_size=(1920, 1080))
    resolved_default = adapter_default.resolve_caption_style(base_style, geom)
    assert resolved_default.adaptation_tier == 3
    assert resolved_default.backplate_enabled is True
    assert resolved_default.backplate_color == "#000000"
    assert resolved_default.backplate_alpha >= 125

    # 2. With allow_backing=False explicitly: falls back to Tier 2 edge strengthening
    policy_no_backing = replace(base_plan.contrast_policy, allow_backing=False)
    plan_no_backing = replace(base_plan, contrast_policy=policy_no_backing)
    adapter_no_backing = ContrastSafetyAdapter(plan_no_backing, analyses=frames, video_size=(1920, 1080))
    resolved_no_backing = adapter_no_backing.resolve_caption_style(base_style, geom)
    assert resolved_no_backing.backplate_enabled is False
    assert resolved_no_backing.adaptation_tier != 3  # Falls back to Tier 2 edge strengthening
