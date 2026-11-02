"""Compatibility tests for centralized style and preset resolution."""

from __future__ import annotations

import unittest

from magic_hour_subtitles.core.models import LayoutConfig, PipelineConfig, StyleConfig
from magic_hour_subtitles._3_creative.style.platform_presets import (
    resolve_legacy_preset_style,
    resolve_platform_preset,
    resolve_preset,
)
from magic_hour_subtitles.core.contracts import CaptionStyleMode
from magic_hour_subtitles._3_creative.style.style_behavior import (
    renderer_mode_identifier,
    resolve_pipeline_style,
    resolve_style_behavior,
)
from scripts.benchmark.utils import BENCHMARK_STYLE_VARIANTS


class StyleResolutionTests(unittest.TestCase):
    def test_semantic_modes_are_canonical_and_retired_strings_are_rejected(self):
        expected = {
            "baseline": CaptionStyleMode.CLASSIC,
            "v1": CaptionStyleMode.EDITORIAL,
            "v2": CaptionStyleMode.POLISHED,
            "v3": CaptionStyleMode.DYNAMIC,
        }
        self.assertEqual(
            [mode.value for mode in CaptionStyleMode],
            ["classic", "editorial", "polished", "dynamic"],
        )
        for legacy, mode in expected.items():
            with self.subTest(legacy=legacy):
                with self.assertRaises(ValueError):
                    CaptionStyleMode(legacy)
                self.assertIs(CaptionStyleMode(mode.value), mode)
                self.assertEqual(renderer_mode_identifier(mode), mode.value)


    def test_mode_accepts_serialized_value_and_rejects_unknown(self):
        self.assertIs(StyleConfig(caption_style_mode="polished").caption_style_mode, CaptionStyleMode.POLISHED)
        self.assertIs(StyleConfig().caption_style_mode, CaptionStyleMode.CLASSIC)
        with self.assertRaises(ValueError):
            StyleConfig(caption_style_mode="v3")

    def test_creative_inputs_promote_classic_to_dynamic(self):
        config = PipelineConfig("input.mp4", "output.mp4", StyleConfig(), LayoutConfig(), ai_creative=True)
        resolved, behavior = resolve_pipeline_style(config)
        self.assertIs(behavior.mode, CaptionStyleMode.DYNAMIC)
        self.assertIs(resolved.style.caption_style_mode, CaptionStyleMode.DYNAMIC)
        self.assertIs(config.style.caption_style_mode, CaptionStyleMode.CLASSIC)

    def test_pipeline_resolution_is_copy_on_write(self):
        original = PipelineConfig(
            "input.mp4",
            "output.mp4",
            StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC),
            LayoutConfig(),
            ai_creative=False, behind_subject=True,
        )
        resolved, behavior = resolve_pipeline_style(original)
        self.assertTrue(original.behind_subject)
        self.assertFalse(resolved.behind_subject)
        self.assertTrue(resolved.dynamic_captions)
        self.assertFalse(resolved.smart_placement)
        self.assertTrue(resolved.style.caption_style_mode is CaptionStyleMode.DYNAMIC)
        self.assertTrue(behavior.progressive_reveal)

    def test_explicit_smart_placement_remains_enabled_for_dynamic(self):
        original = PipelineConfig(
            "input.mp4",
            "output.mp4",
            StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC),
            LayoutConfig(),
            ai_creative=False, smart_placement=True,
        )

        resolved, _behavior = resolve_pipeline_style(original)

        self.assertTrue(resolved.smart_placement)

    def test_behavior_matches_every_mode(self):
        for mode in CaptionStyleMode:
            with self.subTest(mode=mode):
                behavior = resolve_style_behavior(StyleConfig(caption_style_mode=mode))
                self.assertIs(behavior.mode, mode)

    def test_benchmark_variant_mapping_names_mode_paths(self):
        variant = BENCHMARK_STYLE_VARIANTS[CaptionStyleMode.DYNAMIC]
        self.assertEqual(variant.output_subfolder, "dynamic_outputs")
        self.assertEqual(variant.metadata_suffix, "_dynamic.json")
        self.assertEqual(
            variant.comparison_suffix,
            "_dynamic_comparison.mp4",
        )

    def test_combined_preset_payload_is_backward_compatible(self):
        platform = resolve_platform_preset("tiktok", 1080, 1920)
        legacy_style = resolve_legacy_preset_style("tiktok")
        self.assertEqual(
            resolve_preset("tiktok", 1080, 1920),
            {**platform, **legacy_style},
        )


if __name__ == "__main__":
    unittest.main()
