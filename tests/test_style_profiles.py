"""Manual policy contracts and static routing through the existing engine."""

import tempfile
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path
from unittest.mock import Mock, patch

from click.testing import CliRunner

from magic_hour_subtitles.caption_analysis import analyze_captions
from magic_hour_subtitles.cli import main
from magic_hour_subtitles.layout import LayoutEngine, resolve_visual_config
from magic_hour_subtitles.models import Caption, LayoutConfig, PipelineConfig, StyleConfig, VideoInfo, Word
from magic_hour_subtitles.pipeline import run_pipeline
from magic_hour_subtitles.styles import apply_style_profile, get_word_font_role
from magic_hour_subtitles.style_profiles import (
    ContentCategory, PlacementPolicyType, StyleFamily, resolve_style_profile,
)
from magic_hour_subtitles.typography import measure_word, resolve_font_pair
from magic_hour_subtitles.models import FontRole


class StyleProfileTests(unittest.TestCase):
    def test_contracts_and_config_parsing(self):
        self.assertEqual({c.name for c in ContentCategory}, {
            'PODCAST_INTERVIEW', 'TALKING_HEAD', 'EDUCATIONAL_TUTORIAL',
            'PRODUCT_TECH', 'SOCIAL_ENTERTAINMENT', 'GAMING_STREAM', 'SPORTS',
            'CINEMATIC_STORY', 'OTHER',
        })
        self.assertEqual(len(StyleFamily), 6)
        self.assertEqual(len(PlacementPolicyType), 5)
        for category in ContentCategory:
            config = PipelineConfig('in.mp4', 'out.mp4', StyleConfig(), LayoutConfig(),
                                    content_category=category.value)
            self.assertIs(config.content_category, category)
        with self.assertRaises(ValueError):
            PipelineConfig('in.mp4', 'out.mp4', StyleConfig(), LayoutConfig(), content_category='invalid')
        with self.assertRaises(ValueError):
            resolve_style_profile('invalid')

    def test_profiles_and_fallback_are_immutable(self):
        for category in ContentCategory:
            profile = resolve_style_profile(category)
            expected = StyleFamily.POLISHED_PROMO if category is ContentCategory.PRODUCT_TECH else StyleFamily.CLEAN_EDITORIAL
            self.assertIs(profile.style_family, expected)
            self.assertIs(profile.placement_policy, PlacementPolicyType.BOTTOM_CENTER_SAFE)
        with self.assertRaises(FrozenInstanceError):
            profile.style_family = StyleFamily.CINEMATIC

    def test_polished_promo_uses_restrained_sans_hero_only(self):
        video = VideoInfo(1280, 720, 30, 2)
        base, _ = resolve_visual_config(
            video, StyleConfig(style_v3=True), LayoutConfig(),
        )
        clean = apply_style_profile(
            base, resolve_style_profile(ContentCategory.TALKING_HEAD),
        )
        promo = apply_style_profile(
            base, resolve_style_profile(ContentCategory.PRODUCT_TECH),
        )

        self.assertEqual(clean.font_pair.key, 'font-profile:editorial-sans-script-accent')
        self.assertEqual(resolve_font_pair(clean.font_pair).highlight_font.key,
                         'allura_regular')
        self.assertEqual(promo.font_pair.key, 'font-profile:geometric-tech-space-grotesk')
        promo_type = resolve_font_pair(promo.font_pair)
        self.assertEqual(promo_type.highlight_font.key, 'space_grotesk_bold')
        self.assertNotEqual(promo_type.highlight_font.key, 'allura_regular')
        self.assertNotEqual(promo.font_path, clean.font_path)
        self.assertEqual(promo.primary_tracking_em, clean.primary_tracking_em)
        self.assertAlmostEqual(promo.editorial_scale, 1.10, delta=.005)
        self.assertGreater(promo.white_glow_highlight_alpha,
                           clean.white_glow_highlight_alpha)

        plan = analyze_captions([Caption([
            Word('The', 0, .2), Word('OLED', .2, .6),
            Word('display', .6, 1.0), Word('shines', 1.0, 1.4),
        ])])[0]
        roles = [get_word_font_role(plan, index, promo)
                 for index in range(len(plan.caption.words))]
        self.assertLessEqual(roles.count(FontRole.HIGHLIGHT), 1)
        hero = roles.index(FontRole.HIGHLIGHT)
        self.assertEqual(measure_word(promo, plan.caption.words[hero].text,
                                      FontRole.HIGHLIGHT, promo.editorial_scale).font.getname()[0],
                         'Space Grotesk')

    def test_acronym_caption_still_has_at_most_one_hero(self):
        plan = analyze_captions([Caption([
            Word('GPU', 0, .2), Word('CPU', .2, .4), Word('RTX', .4, .6),
            Word('OLED', .6, .8), Word('SSD', .8, 1.0),
        ])])[0]
        style, _ = resolve_visual_config(
            VideoInfo(1280, 720, 30, 2), StyleConfig(style_v3=True), LayoutConfig(),
        )
        promo = apply_style_profile(
            style, resolve_style_profile(ContentCategory.PRODUCT_TECH),
        )
        roles = [get_word_font_role(plan, index, promo)
                 for index in range(len(plan.caption.words))]
        self.assertLessEqual(roles.count(FontRole.HIGHLIGHT), 1)

    def test_static_geometry_in_both_orientations(self):
        for width, height in ((1080, 1920), (1920, 1080)):
            with self.subTest(size=(width, height)):
                video = VideoInfo(width, height, 30, 2)
                style, layout = resolve_visual_config(
                    video, StyleConfig(style_v3=True),
                    LayoutConfig(position=PlacementPolicyType.BOTTOM_CENTER_SAFE.value,
                                 margin_x=100, margin_y=120),
                )
                engine = LayoutEngine(video, style, layout)
                plan = analyze_captions([Caption([Word('Laptop', .1, .5)])])[0]
                first = engine._position_dynamic_caption(plan)
                self.assertEqual(first, engine._position_dynamic_caption(plan))
                self.assertAlmostEqual(first[0][1].x, width / 2, delta=1)
                block_width, block_height = engine.measure_dynamic_caption(plan)
                top = engine._fixed_block_top(block_height)
                self.assertGreaterEqual(top, layout.margin_y)
                self.assertGreater(top, height / 2)
                self.assertLessEqual(top + block_height, height - layout.margin_y)
                self.assertLessEqual(block_width, width - 2 * layout.margin_x)

    def test_cli_accepts_categories_and_rejects_invalid_values(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / 'in.mp4'
            source.touch()
            with patch('magic_hour_subtitles.ffmpeg.get_ffmpeg_exe', return_value='ffmpeg'), \
                 patch('magic_hour_subtitles.ffmpeg.get_ffmpeg_version', return_value='test'), \
                 patch('magic_hour_subtitles.ffmpeg.get_video_info', return_value=VideoInfo(640, 360, 30, 1)), \
                 patch('magic_hour_subtitles.pipeline.run_pipeline') as pipeline:
                for category in ContentCategory:
                    result = CliRunner().invoke(main, [str(source), '--content-category', category.value])
                    self.assertEqual(result.exit_code, 0, result.output)
                    self.assertIs(pipeline.call_args.args[0].content_category, category)
                pipeline.reset_mock()
                result = CliRunner().invoke(main, [str(source), '--content-category', 'invalid'])
                self.assertEqual(result.exit_code, 2)
                pipeline.assert_not_called()
                result = CliRunner().invoke(main, [str(source)])
                self.assertEqual(result.exit_code, 0, result.output)
                self.assertIsNone(pipeline.call_args.args[0].content_category)

    def test_policy_skips_spatial_work_and_legacy_routing_is_preserved(self):
        # Exercise both explicit adaptive V3 and default V3. Neither legacy
        # configuration is redefined by the new optional policy layer.
        for category in (None, ContentCategory.PRODUCT_TECH):
            for smart in (False, True):
                for v3 in (False, True):
                    with self.subTest(category=category, smart=smart, v3=v3), tempfile.TemporaryDirectory() as temp:
                        source = Path(temp) / 'in.mp4'
                        source.touch()
                        words = [Word('great', .1, .4), Word('laptop', .5, .9)]
                        config = PipelineConfig(
                            source, Path(temp) / 'out.mp4', StyleConfig(
                                style_v3=v3, font_size=22,
                                font_path=str(Path(__file__).resolve().parents[1] / 'magic_hour_subtitles/fonts/Montserrat-ExtraBold.ttf'),
                            ),
                            LayoutConfig(position='top', margin_x=40, margin_y=30),
                            smart_placement=smart, behind_subject=True,
                            content_category=category,
                        )
                        diagnostics = Mock()
                        with patch('magic_hour_subtitles.pipeline.transcribe', return_value=words), \
                             patch('magic_hour_subtitles.pipeline.align_words', return_value=words), \
                             patch('magic_hour_subtitles.pipeline.extract_audio'), \
                             patch('magic_hour_subtitles.pipeline.VisionAnalyzer') as vision, \
                             patch('magic_hour_subtitles.pipeline.PlacementPlanner') as planner, \
                             patch('magic_hour_subtitles.pipeline.OcclusionPlanner') as occlusion, \
                             patch('magic_hour_subtitles.pipeline.compose') as compose:
                            vision.return_value.analyze.return_value = []
                            planner.return_value.plan.return_value = []
                            run_pipeline(config, video_info=VideoInfo(640, 360, 30, 2),
                                         diagnostics_callback=diagnostics)
                            if category is not None or (v3 and not smart):
                                vision.assert_not_called()
                                planner.assert_not_called()
                                occlusion.assert_not_called()
                            else:
                                vision.return_value.analyze.assert_called_once()
                                planner.return_value.plan.assert_called_once()
                            self.assertTrue(compose.call_args.kwargs['states'])
                            rendered_style = compose.call_args.kwargs['style']
                            if v3:
                                self.assertEqual(
                                    (rendered_style.font_pair.key
                                     if hasattr(rendered_style.font_pair, 'key')
                                     else rendered_style.font_pair),
                                    ('font-profile:geometric-tech-space-grotesk'
                                     if category is not None else 'veed_script'),
                                )
                            if category is not None:
                                self.assertFalse(compose.call_args.kwargs.get('behind_subject', False))
                        observed = diagnostics.call_args.args[0]
                        self.assertEqual(observed.resolved_layout.position,
                                         'bottom-center-safe' if category is not None else 'top')
                        self.assertEqual(observed.style_profile,
                                         resolve_style_profile(category) if category is not None else None)
                        self.assertEqual(config.layout.position, 'top')
                        self.assertEqual(config.smart_placement, smart)
                        self.assertTrue(config.behind_subject)


if __name__ == '__main__':
    unittest.main()
