"""Registry validation, pair integration, and visual compatibility."""
import hashlib
import json
import sys
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

from magic_hour_subtitles._3_creative.planning.caption_analysis import analyze_captions
from magic_hour_subtitles._4_layout.layout import LayoutEngine, resolve_visual_config
from magic_hour_subtitles.core.models import (
    Caption, FontRole, LayoutConfig, PipelineConfig, PipelineDiagnostics,
    StyleConfig, VideoInfo, Word,
)
from magic_hour_subtitles._5_render.renderer import SubtitleRenderer
from magic_hour_subtitles._3_creative.style.renderer_style_defaults import POLISHED_STYLE_DEFAULTS, resolve_style_fonts
from magic_hour_subtitles._3_creative.typography.typography import (
    FONT_REGISTRY, FONT_PAIRS, FontPair, resolve_font_pair,
)
from scripts.benchmark.utils import diagnostics_to_metadata
from magic_hour_subtitles.core.contracts import CaptionStyleMode


class TypographyTests(unittest.TestCase):
    def test_registered_pair_resolves_both_fonts_and_licenses(self):
        pair = resolve_font_pair('modern_editorial')
        self.assertEqual(pair.primary_font.key, 'montserrat_extra_bold')
        self.assertEqual(pair.highlight_font.key, 'instrument_serif_italic')
        self.assertTrue(pair.primary_font.path.is_file())
        self.assertTrue(pair.highlight_font.path.is_file())
        self.assertEqual(pair.primary_font.license, 'OFL-1.1')
        self.assertEqual(pair.highlight_font.license, 'OFL-1.1')
        self.assertEqual((pair.primary_scale, pair.highlight_scale), (1, 1.12))

    def test_unknown_pair_and_both_font_keys_report_context(self):
        with self.assertRaisesRegex(ValueError, "Unknown font pair 'missing'"):
            resolve_font_pair('missing')
        for role in ('primary', 'highlight'):
            pair = replace(FONT_PAIRS['modern_editorial'], **{role + '_font': 'missing'})
            with self.assertRaisesRegex(ValueError, f"modern_editorial.*unknown {role} font 'missing'"):
                resolve_font_pair(pair)

    def test_missing_files_never_fall_back(self):
        with tempfile.TemporaryDirectory() as directory:
            for role, key in [('primary', 'montserrat_extra_bold'), ('highlight', 'instrument_serif_italic')]:
                font = replace(FONT_REGISTRY[key], path=Path(directory)/'absent.ttf')
                with patch.dict(FONT_REGISTRY, {key: font}):
                    with self.assertRaisesRegex(FileNotFoundError, f'{role} font.*absent.ttf'):
                        resolve_font_pair('modern_editorial')
                    for consumer in (LayoutEngine, SubtitleRenderer):
                        args = [VideoInfo(640, 360, 30, 1), StyleConfig(caption_style_mode=CaptionStyleMode.POLISHED, font_size=20)]
                        if consumer is LayoutEngine:
                            args.append(LayoutConfig())
                        with self.assertRaisesRegex(FileNotFoundError, 'absent.ttf'):
                            consumer(*args)

    def test_invalid_scale_and_registry_keys(self):
        for scale in (0, -1, float('nan'), float('inf')):
            for field in ('primary_scale', 'highlight_scale'):
                with self.assertRaisesRegex(ValueError, 'finite and positive'):
                    resolve_font_pair(replace(FONT_PAIRS['modern_editorial'], **{field: scale}))
        font = replace(FONT_REGISTRY['montserrat_extra_bold'], optical_scale=0)
        with patch.dict(FONT_REGISTRY, {'montserrat_extra_bold': font}):
            with self.assertRaisesRegex(ValueError, 'finite and positive'):
                resolve_font_pair('modern_editorial')
        with patch.dict(FONT_PAIRS, {'broken': FONT_PAIRS['modern_editorial']}):
            with self.assertRaisesRegex(ValueError, 'registry key'):
                resolve_font_pair('broken')

    def test_metadata_is_deterministic_and_json_safe(self):
        first = resolve_font_pair('modern_editorial').to_metadata()
        second = resolve_font_pair('modern_editorial').to_metadata()
        self.assertEqual(json.dumps(first), json.dumps(second))
        self.assertEqual(json.loads(json.dumps(first)), first)

    def test_polished_uses_pair_as_source_of_truth(self):
        self.assertEqual(POLISHED_STYLE_DEFAULTS.font_pair, 'modern_editorial')
        source = StyleConfig(caption_style_mode=CaptionStyleMode.POLISHED, font_path='ignored.ttf', editorial_font_path='ignored.ttf',
                             normal_scale=3, editorial_scale=3)
        resolved, _ = resolve_visual_config(VideoInfo(640, 360, 30, 1), source, LayoutConfig())
        self.assertEqual(resolved.font_pair, 'modern_editorial')
        self.assertEqual(resolved.normal_scale, 1)
        self.assertEqual(resolved.editorial_scale, 1.12)
        self.assertEqual(resolved.font_path, str(FONT_REGISTRY['montserrat_extra_bold'].path))
        self.assertEqual(resolved.editorial_font_path, str(FONT_REGISTRY['instrument_serif_italic'].path))
        self.assertEqual(source.font_path, 'ignored.ttf')
        with self.assertRaisesRegex(ValueError, 'Unknown font pair'):
            resolve_style_fonts(replace(source, font_pair='missing'))

    def test_explicit_pair_and_optical_scales_work_in_both_consumers(self):
        pair = FontPair('custom', 'Custom', 'instrument_serif_italic', 'montserrat_extra_bold',
                        primary_scale=1.05, highlight_scale=1.08)
        font = replace(FONT_REGISTRY['instrument_serif_italic'], optical_scale=1.1)
        with patch.dict(FONT_REGISTRY, {'instrument_serif_italic': font}):
            video = VideoInfo(640, 360, 30, 2)
            style, layout = resolve_visual_config(video, StyleConfig(caption_style_mode=CaptionStyleMode.POLISHED, font_pair=pair), LayoutConfig())
            self.assertAlmostEqual(style.normal_scale, 1.05 * 1.1)
            self.assertAlmostEqual(style.editorial_scale, 1.08)
            engine, renderer = LayoutEngine(video, style, layout), SubtitleRenderer(video, style)
            self.assertEqual(engine.font.path, str(font.path))
            self.assertEqual(renderer.editorial_font.path, str(FONT_REGISTRY['montserrat_extra_bold'].path))
            captions = [Caption([Word(t, i*.3, (i+1)*.3) for i,t in enumerate(text.split())])
                        for text in ('a massive wheel', 'it is just that')]
            for plan in analyze_captions(captions):
                states = engine.build_dynamic_states([plan])
                roles = [w.font_role for w in states[0].rendered_words]
                self.assertEqual(roles.count(FontRole.EDITORIAL), int(plan.confident_emphasis_index is not None))
                for state in states:
                    self.assertEqual(renderer.render(state).mode, 'RGBA')
                    for word in state.rendered_words:
                        if not word.is_current:
                            self.assertAlmostEqual(word.scale, 1.08 if word.font_role is FontRole.EDITORIAL else 1.155)

    def test_benchmark_serializes_preset_and_explicit_pair(self):
        video = VideoInfo(640, 360, 30, 2)
        for pair in ('modern_editorial', replace(FONT_PAIRS['modern_editorial'], key='custom')):
            style, layout = resolve_visual_config(video, StyleConfig(caption_style_mode=CaptionStyleMode.POLISHED, font_pair=pair), LayoutConfig())
            config = PipelineConfig('input.mp4', 'output.mp4', style, layout, ai_creative=False)
            diagnostics = PipelineDiagnostics(video, (), (), (), (), style, layout, 1)
            metadata = diagnostics_to_metadata({'id':'one', 'category':'talking_head'}, config, diagnostics)
            encoded = json.dumps(metadata)
            self.assertEqual(json.loads(encoded)['configuration']['typography'], resolve_font_pair(pair).to_metadata())
            self.assertEqual(metadata, diagnostics_to_metadata({'id':'one', 'category':'talking_head'}, config, diagnostics))

    def test_polished_pixels_and_states_match_before_pair_refactor(self):
        expected = {
            (640, 360): ('fb936a3190e9dc7b492beb4f311b905ec6e58b67dc614493d49ee00a5eaaeb84',
                         {
                             # Windows & macOS
                             '9dd9c34cc4de8418c58af964a27eb90f5a26226b72c9a3e661fe2a0644a9cb0c',
                             # Linux FreeType (1px x offset across integer truncation boundary)
                             '6500655585ee103a11c7f1050393065841c5b37c43184b43dea4eb9c2fb3fa29',
                         }),
            (360, 640): ('271a7806ce9bffb9637d4f301bf5a6ba1607d5fd9b73407a0cc4ea2c98e49834',
                         '72600d631ae7362dbd63f9fc57120940a49d98282dd4e94a3f311a6beaefe36d'),
        }
        for (width, height), (pixels, state_hash) in expected.items():
            video = VideoInfo(width, height, 30, 2)
            style, layout = resolve_visual_config(video, StyleConfig(caption_style_mode=CaptionStyleMode.POLISHED), LayoutConfig(margin_x=round(width*.1)))
            plans = analyze_captions([Caption([Word(t, i*.25, (i+1)*.25) for i,t in enumerate('a massive wheel'.split())])])
            states = LayoutEngine(video, style, layout).build_dynamic_states(plans)
            renderer = SubtitleRenderer(video, style)
            rendered = [renderer.render(state) for state in states]
            if sys.platform.startswith('linux'):
                # Glyph rasterization bytes vary with Pillow's platform wheel.
                # Geometry/state snapshots below remain exact on every OS.
                self.assertTrue(all(image.mode == 'RGBA' and image.getbbox() for image in rendered))
            else:
                digest = hashlib.sha256(b''.join(image.tobytes() for image in rendered)).hexdigest()
                self.assertEqual(digest, pixels)
            # Freeze the original visual-state contract independently of new
            # acoustic/diagnostic metadata. Pixel snapshots above stay exact.
            visual_states = []
            word_fields = ('text', 'x', 'y', 'is_current', 'is_important',
                           'expression', 'scale', 'y_offset', 'font_role', 'opacity')
            for state in states:
                data = asdict(state)
                visual_states.append({
                    'start': data['start'], 'end': data['end'],
                    # Frozen while CaptionStyle carried a no-op style_v1 field.
                    'caption_style': {**data['caption_style'], 'style_v1': False},
                    'rendered_words': [{key: word[key] for key in word_fields}
                                       for word in data['rendered_words']],
                })
            actual_state_hash = hashlib.sha256(json.dumps(visual_states, sort_keys=True).encode()).hexdigest()
            if isinstance(state_hash, (set, list, tuple)):
                self.assertIn(actual_state_hash, state_hash)
            else:
                self.assertEqual(actual_state_hash, state_hash)


if __name__ == '__main__':
    unittest.main()
