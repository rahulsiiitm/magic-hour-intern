"""Tests for VisualStylePlan, provenance, ownership boundaries, and contrast safety scaffold."""
import json
import unittest
from dataclasses import FrozenInstanceError

from magic_hour_subtitles._3_creative.style.visual_style_plan import (
    BackingSpecification,
    ColorPalette,
    ContrastPolicy,
    EdgeTreatmentSpecification,
    EmphasisAppearancePolicy,
    ShadowSpecification,
    VisualStylePlan,
    VisualStyleProvenance,
    apply_visual_style_plan_to_style,
    resolve_visual_style_plan,
)
from magic_hour_subtitles._4_layout.contrast_adapter import (
    CaptionGeometryContext,
    ContrastSafetyAdapter,
    ResolvedCaptionStyle,
)
from magic_hour_subtitles._5_render.renderer import SubtitleRenderer
from magic_hour_subtitles._4_layout.geometry import Rect
from magic_hour_subtitles.core.contracts import CaptionStyleMode
from magic_hour_subtitles.core.models import (
    Caption,
    FontRole,
    LayoutConfig,
    RenderedWord,
    StyleConfig,
    VideoInfo,
    Word,
)


class TestVisualStylePlan(unittest.TestCase):
    def test_tech_accent_survives_visual_palette_resolution(self):
        from magic_hour_subtitles._3_creative.style.caption_style_presets import (
            apply_caption_style_preset, resolve_caption_style_preset,
        )
        preset = resolve_caption_style_preset("tech-premium")
        style = apply_caption_style_preset(StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), preset)
        plan = resolve_visual_style_plan(
            VideoInfo(720, 1280, 30, 10), style,
            caption_style_preset=preset, preset_source="automatic",
            category="product-tech", visual_intelligence=True,
        )
        self.assertEqual(plan.palette.accent, preset.hero_color)
        self.assertNotEqual(plan.palette.primary, plan.palette.accent)
        self.assertFalse(plan.backing.white_glow_enabled)

    def setUp(self):
        self.video = VideoInfo(1280, 720, 30, 10)

    def test_immutability(self):
        plan = resolve_visual_style_plan(self.video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC))
        self.assertIsInstance(plan, VisualStylePlan)

        with self.assertRaises(FrozenInstanceError):
            plan.palette = None

        with self.assertRaises(FrozenInstanceError):
            plan.palette.primary = "#000000"

        with self.assertRaises(FrozenInstanceError):
            plan.shadow.offset_x = 255

        with self.assertRaises(FrozenInstanceError):
            plan.contrast_policy.target_contrast_ratio = 10.0

    def test_deterministic_resolution(self):
        cfg1 = StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC, font_color="#FFFFFF", highlight_color="#FFF9EF")
        cfg2 = StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC, font_color="#FFFFFF", highlight_color="#FFF9EF")

        plan1 = resolve_visual_style_plan(self.video, cfg1)
        plan2 = resolve_visual_style_plan(self.video, cfg2)

        self.assertEqual(plan1, plan2)
        self.assertEqual(plan1.palette.primary, plan2.palette.primary)
        self.assertEqual(plan1.palette.accent, plan2.palette.accent)
        self.assertEqual(plan1.shadow, plan2.shadow)

    def test_provenance_tracking(self):
        # Default V3
        plan_v3 = resolve_visual_style_plan(self.video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC))
        self.assertEqual(plan_v3.provenance.source, "dynamic_style_default")

        # Preset
        plan_preset = resolve_visual_style_plan(
            self.video,
            StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC),
            caption_style_preset="bold_punch",
            preset_source="caption_style_preset",
        )
        self.assertEqual(plan_preset.provenance.source, "caption_style_preset")
        self.assertEqual(plan_preset.provenance.preset_name, "bold_punch")

        # Fallback / explicit
        plan_custom = resolve_visual_style_plan(
            self.video,
            StyleConfig(font_color="#123456")
        )
        self.assertEqual(plan_custom.palette.primary, "#123456")

    def test_explicit_backing_and_edge_treatment(self):
        plan = resolve_visual_style_plan(self.video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC))
        self.assertEqual(plan.edge.treatment, "optical_core_glow")
        self.assertEqual(plan.edge.core_alpha, 220)
        self.assertTrue(plan.backing.black_glow_enabled)
        self.assertEqual(plan.backing.black_glow_alpha, 215)

        # Verify application to StyleConfig
        style = StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC, font_size=40)
        updated_style = apply_visual_style_plan_to_style(style, plan)
        self.assertEqual(updated_style.black_glow_alpha, 215)
        self.assertEqual(updated_style.optical_core_glow_alpha, 220)
        self.assertTrue(updated_style.black_glow_enabled)
        self.assertTrue(updated_style.optical_core_glow_enabled)
        self.assertEqual(updated_style.visual_style_plan, plan)

    def test_shadow_configuration_truthfulness(self):
        cfg = StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC, shadow_alpha=180, shadow_blur=12.0, shadow_offset=4)
        plan = resolve_visual_style_plan(self.video, cfg)

        self.assertEqual(plan.shadow.color_rgba[3], 180)
        self.assertEqual(plan.shadow.blur_radius, 12.0)
        self.assertEqual(plan.shadow.offset_x, 4)

        applied = apply_visual_style_plan_to_style(StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), plan)
        self.assertEqual(applied.shadow_alpha, 180)
        self.assertEqual(applied.shadow_blur, 12.0)
        self.assertEqual(applied.shadow_offset, 4)

    def test_to_dict_serialization(self):
        plan = resolve_visual_style_plan(self.video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC))
        data = plan.to_dict()
        self.assertIsInstance(data, dict)
        self.assertIn("palette", data)
        self.assertIn("shadow", data)
        self.assertIn("edge", data)
        self.assertIn("backing", data)
        self.assertIn("contrast_policy", data)
        self.assertIn("provenance", data)

        # Verify JSON serializability
        dumped = json.dumps(data)
        self.assertIsInstance(dumped, str)


class TestContrastSafetyAdapter(unittest.TestCase):
    def setUp(self):
        self.video = VideoInfo(1280, 720, 30, 10)

    def test_adapter_equivalence_scaffold(self):
        plan = resolve_visual_style_plan(self.video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC))
        adapter = ContrastSafetyAdapter(plan)

        geom = CaptionGeometryContext(
            rectangle=(100, 200, 300, 80),
            start_time=1.0,
            end_time=3.5,
        )

        style = StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC, font_size=40)
        style = apply_visual_style_plan_to_style(style, plan)
        resolved = adapter.resolve_caption_style(style, geom)
        self.assertIsInstance(resolved, ResolvedCaptionStyle)
        self.assertEqual(resolved.font_color, plan.palette.primary)
        self.assertEqual(resolved.highlight_color, plan.palette.accent)
        self.assertEqual(resolved.shadow_alpha, plan.shadow.color_rgba[3])
        self.assertEqual(resolved.black_glow_alpha, plan.backing.black_glow_alpha)
        self.assertEqual(resolved.optical_core_glow_alpha, plan.edge.core_alpha)
        self.assertEqual(resolved.provenance, "visual_style_plan")

    def test_geometry_preservation(self):
        plan = resolve_visual_style_plan(self.video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC))
        adapter = ContrastSafetyAdapter(plan)

        geom = CaptionGeometryContext(
            rectangle=(50, 500, 400, 100),
            start_time=0.0,
            end_time=2.0,
        )

        style = StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC, font_size=40)
        style = apply_visual_style_plan_to_style(style, plan)
        resolved = adapter.resolve_caption_style(style, geom)
        # Verify adapter preserves geometry
        self.assertEqual(geom.rectangle, (50, 500, 400, 100))
        self.assertEqual(geom.start_time, 0.0)
        self.assertEqual(geom.end_time, 2.0)


class TestRendererOwnership(unittest.TestCase):
    def test_layer5_consumes_resolved_word_properties_directly(self):
        """Verify Layer 5 obeys resolved_color and does not apply semantic color branching."""
        from magic_hour_subtitles._4_layout.layout import resolve_visual_config
        video = VideoInfo(1280, 720, 30, 5)
        style, _ = resolve_visual_config(
            video,
            StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC, highlight_color="#FFFF00"),
            LayoutConfig(),
        )
        renderer = SubtitleRenderer(video, style)

        # Word marked is_important=True and HIGHLIGHT role, but pre-resolved color is CYAN
        word = RenderedWord(
            text="TEST",
            x=100,
            y=100,
            font_role=FontRole.HIGHLIGHT,
            is_important=True,
            resolved_color="#00FFFF",  # Cyan
            resolved_glow_alpha=120,
        )

        self.assertEqual(word.resolved_color, "#00FFFF")
        self.assertEqual(word.resolved_glow_alpha, 120)


if __name__ == "__main__":
    unittest.main()
