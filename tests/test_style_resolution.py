"""Compatibility tests for centralized style and preset resolution."""

from __future__ import annotations

import unittest

from src.core.models import LayoutConfig, PipelineConfig, StyleConfig
from src._3_creative.style.presets import (
    resolve_legacy_preset_style,
    resolve_platform_preset,
    resolve_preset,
)
from src._3_creative.style.style_resolver import (
    CaptionStyleMode,
    StyleVersion,
    legacy_style_identifier,
    resolve_pipeline_style,
    resolve_style_behavior,
    select_style_version,
    style_flags,
)
from scripts.benchmark_utils import resolve_benchmark_style_variant


class StyleResolutionTests(unittest.TestCase):
    def test_semantic_modes_are_canonical_and_legacy_strings_still_parse(self):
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
                self.assertIs(CaptionStyleMode(legacy), mode)
                self.assertEqual(legacy_style_identifier(mode), legacy)

    def test_deprecated_version_enum_retains_legacy_values(self):
        self.assertEqual(
            [version.value for version in StyleVersion],
            ["baseline", "v1", "v2", "v3"],
        )

    def test_version_precedence_matches_legacy_pipeline(self):
        style = StyleConfig(style_v1=True, style_v2=True)
        self.assertIs(select_style_version(style), StyleVersion.V2)
        self.assertIs(
            select_style_version(style, style_v3=True),
            StyleVersion.V3,
        )

    def test_pipeline_resolution_is_copy_on_write(self):
        original = PipelineConfig(
            "input.mp4",
            "output.mp4",
            StyleConfig(style_v3=True),
            LayoutConfig(),
            ai_creative=False, behind_subject=True,
        )
        resolved, behavior = resolve_pipeline_style(original)
        self.assertTrue(original.behind_subject)
        self.assertFalse(resolved.behind_subject)
        self.assertTrue(resolved.dynamic_captions)
        self.assertFalse(resolved.smart_placement)
        self.assertTrue(resolved.style_v3)
        self.assertTrue(behavior.progressive_reveal)

    def test_explicit_smart_placement_remains_enabled_for_v3(self):
        original = PipelineConfig(
            "input.mp4",
            "output.mp4",
            StyleConfig(style_v3=True),
            LayoutConfig(),
            ai_creative=False, smart_placement=True,
        )

        resolved, _behavior = resolve_pipeline_style(original)

        self.assertTrue(resolved.smart_placement)

    def test_flags_round_trip_all_current_versions(self):
        for version in StyleVersion:
            with self.subTest(version=version):
                flags = style_flags(version)
                behavior = resolve_style_behavior(**flags)
                self.assertIs(behavior.version, version)

    def test_benchmark_variant_mapping_preserves_paths(self):
        variant = resolve_benchmark_style_variant(style_v3=True)
        self.assertEqual(variant.output_subfolder, "style_v3_outputs")
        self.assertEqual(variant.metadata_suffix, "_style_v3.json")
        self.assertEqual(
            variant.comparison_suffix,
            "_style_v3_comparison.mp4",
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
