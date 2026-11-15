"""Regressions reproduced by the September codebase audit."""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

try:
    import cv2
    import numpy as np
except ImportError:
    raise unittest.SkipTest("cv2 not installed")
from collections import OrderedDict
from click.testing import CliRunner

from magic_hour_subtitles._2_speech.caption_chunker import chunk_words
from magic_hour_subtitles._4_layout.temporal import normalise_timeline
from magic_hour_subtitles._5_render.compositor import compose
from magic_hour_subtitles._0_media.ffmpeg import run_ffmpeg
from magic_hour_subtitles.core.models import (
    Caption, FrameAnalysis, LayoutConfig, PipelineConfig, PipelineDiagnostics,
    Placement, PlacementPlan, RenderedWord, StyleConfig, SubtitleState,
    VideoInfo, VisionConfig, Word,
)
from magic_hour_subtitles._3_creative.planning.caption_analysis import analyze_captions
from magic_hour_subtitles._1_understanding.vision import VisionAnalyzer
from scripts.benchmark.utils import diagnostics_to_metadata
from magic_hour_subtitles.pipeline import run_pipeline
from magic_hour_subtitles.pipeline_support import _export_srt
from magic_hour_subtitles.cli import main
from magic_hour_subtitles._3_creative.style.renderer_style_defaults import resolve_dynamic_style
from magic_hour_subtitles._2_speech.alignment import align_to_script
from magic_hour_subtitles.core.contracts import CaptionStyleMode


FONT = Path(__file__).resolve().parents[1] / 'assets/fonts/Montserrat/static/Montserrat-Bold.ttf'


class AuditFixTests(unittest.TestCase):
    def test_cli_defaults_to_dynamic_captions(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'in.mp4'
            source.write_bytes(b'placeholder')
            with patch('magic_hour_subtitles._0_media.ffmpeg.get_ffmpeg_exe', return_value='ffmpeg'), \
                 patch('magic_hour_subtitles._0_media.ffmpeg.get_ffmpeg_version', return_value='test'), \
                 patch('magic_hour_subtitles._0_media.ffmpeg.get_video_info', return_value=VideoInfo(320, 180, 30, 1)), \
                 patch('magic_hour_subtitles.pipeline.run_pipeline') as pipeline:
                result = CliRunner().invoke(main, [str(source)])
                self.assertEqual(result.exit_code, 0, result.output)
                config = pipeline.call_args.args[0]
                self.assertTrue(config.style.caption_style_mode is CaptionStyleMode.DYNAMIC)
                self.assertTrue(config.dynamic_captions)
                self.assertEqual(config.style.font_size, round(180 * .060))
                pipeline.assert_called_once()
                result = CliRunner().invoke(main, [str(source), '--phrase-aware-chunking'])
                self.assertNotEqual(result.exit_code, 0)
                self.assertIn('--phrase-aware-chunking', result.output)

    def test_srt_uses_dynamic_caption_boundaries(self):
        words = [Word('First', 0, .3), Word('phrase', .3, .6), Word('Later', 2, 2.5)]
        captions = [Caption(words[:2]), Caption(words[2:])]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'captions.srt'
            _export_srt(words, path, captions=captions)
            content = path.read_text()
        self.assertIn('00:00:00,000 --> 00:00:00,600\nFirst phrase', content)
        self.assertIn('00:00:02,000 --> 00:00:02,500\nLater', content)

    def test_failed_compositing_preserves_existing_output(self):
        def fail_after_partial_write(_source, _overlay, output, *_args, **_kwargs):
            output.write_bytes(b'partial')
            raise RuntimeError('encoder failed')

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / 'out.mp4'
            output.write_bytes(b'previous successful output')
            with patch('magic_hour_subtitles._5_render.compositor.run_ffmpeg'), \
                 patch('magic_hour_subtitles._5_render.compositor._compose_final', side_effect=fail_after_partial_write):
                with self.assertRaisesRegex(RuntimeError, 'encoder failed'):
                    compose(root / 'in.mp4', output, [SubtitleState([RenderedWord('hi', 10, 10)], 0, .5)],
                            VideoInfo(320, 180, 30, 1), StyleConfig(font_path=str(FONT), font_size=32))
            self.assertEqual(output.read_bytes(), b'previous successful output')
            self.assertEqual(list(root.iterdir()), [output])

    def test_benchmark_uses_rendered_dynamic_hero_and_distinguishes_no_fixed_baseline(self):
        video = VideoInfo(320, 180, 30, 1)
        plan = analyze_captions([Caption([Word(text, i * .3, (i + 1) * .3)
                                        for i, text in enumerate('as a family'.split())])])[0]
        style = resolve_dynamic_style(video, StyleConfig())
        placement = PlacementPlan(plan, Placement('top-center', 30, 10, 100, 30),
                                  baseline_placement='scene-aware')
        diagnostics = PipelineDiagnostics(video, tuple(plan.caption.words), (plan,),
                                          (placement,), (), style, LayoutConfig(), 1)
        config = PipelineConfig('in.mp4', 'out.mp4', style, LayoutConfig())
        metadata = diagnostics_to_metadata({'id': 'one', 'category': 'talking_head'}, config, diagnostics)
        self.assertEqual(metadata['captions'][0]['hero_word'], 'family')
        self.assertIsNone(metadata['captions'][0]['placement_moved'])
        self.assertFalse(metadata['captions'][0]['placement_changed_from_previous'])

    def test_vision_cache_evicts_by_bytes_and_does_not_retain_oversized_jobs(self):
        small = np.zeros((4, 4), dtype=np.uint8)
        frame = FrameAnalysis(0, 0, 4, 4, small, small, small, small)
        with patch.object(VisionAnalyzer, '_cache', OrderedDict()), \
             patch.object(VisionAnalyzer, 'CACHE_MAX_BYTES', 128):
            analyzer = VisionAnalyzer(VisionConfig())
            analyzer._remember(('a',), [frame])
            analyzer._remember(('b',), [frame])
            analyzer._cache.move_to_end(('a',))
            analyzer._remember(('c',), [frame])
            self.assertEqual(list(analyzer._cache), [('a',), ('c',)])
            analyzer._remember(('large',), [frame] * 3)
            self.assertNotIn(('large',), analyzer._cache)
            analyzer.clear_memory_cache()
            self.assertFalse(analyzer._cache)

    def test_pause_boundary_wins_over_single_word_and_connector_polish(self):
        for token in ('Brief', 'the'):
            words = [Word(token, 0, .3), Word('later', .9, 1.3)]
            for polish in (False, True):
                self.assertEqual([c.words for c in chunk_words(words, phrase_polish=polish)],
                                 [[words[0]], [words[1]]])

    def test_dynamic_false_and_zero_overrides_survive_pipeline_resolution(self):
        video = VideoInfo(320, 180, 30, 1)
        overrides = dict(white_glow_enabled=False, speech_anchored_reveal=False,
                         caption_enter_enabled=False, word_reveal_delay_ms=0,
                         perceptual_word_offset_ms=0, word_reveal_duration_ms=0,
                         highlight_reveal_duration_ms=0, caption_enter_duration_ms=0,
                         caption_enter_y_offset_ratio=0)
        unresolved = StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC, **overrides)
        resolved = resolve_dynamic_style(video, unresolved)
        self.assertEqual(resolve_dynamic_style(video, resolved), resolved)
        defaults = resolve_dynamic_style(video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC))
        self.assertTrue(defaults.white_glow_enabled)
        self.assertTrue(defaults.speech_anchored_reveal)
        self.assertEqual(defaults.word_reveal_delay_ms, 130)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'in.mp4'
            source.write_bytes(b'placeholder')
            for style in (unresolved, resolved):
                with self.subTest(resolved=bool(style.font_path)), \
                     patch('magic_hour_subtitles.pipeline.extract_audio'), \
                     patch('magic_hour_subtitles.pipeline.transcribe', return_value=[Word('hello', 0, .5)]), \
                     patch('magic_hour_subtitles.pipeline.VisionAnalyzer.analyze', return_value=[]), \
                     patch('magic_hour_subtitles.pipeline.compose') as compositor:
                    run_pipeline(PipelineConfig(source, root / 'out.mp4', style, LayoutConfig()),
                                 video_info=video)
                    actual = compositor.call_args.kwargs['style']
                    for name, value in overrides.items():
                        self.assertEqual(getattr(actual, name), value, name)

    def test_matching_and_corrected_script_words_preserve_source_metadata(self):
        original = Word('hello', .1, .3, confidence=.42, asr_start=.1, asr_end=.3,
                        aligned_start=.12, aligned_end=.32)
        before = asdict(original)
        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory) / 'script.txt'
            for text in ('Hello', 'goodbye'):
                script.write_text(text, encoding='utf-8')
                self.assertEqual(align_to_script([original], script), [replace(original, text=text)])
        self.assertEqual(asdict(original), before)

    def test_interpolated_script_tokens_keep_source_interval_separate(self):
        original = Word('something', .1, .7, confidence=.42, asr_start=.1, asr_end=.7)
        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory) / 'script.txt'
            script.write_text('some thing', encoding='utf-8')
            result = align_to_script([original], script)
        self.assertEqual([(w.start, w.end) for w in result], [(.1, .4), (.4, .7)])
        for word in result:
            self.assertEqual((word.asr_start, word.asr_end), (.1, .7))
            self.assertEqual((word.aligned_start, word.aligned_end), (word.start, word.end))
            self.assertEqual(word.confidence, .42)
            self.assertAlmostEqual(word.visual_reveal_time(0), word.aligned_start)

    def test_normalization_preserves_entrance_metadata(self):
        original = SubtitleState(start=-.1, end=1, is_caption_entrance=True,
                                 caption_enter_progress=.5)
        self.assertEqual(normalise_timeline([original], .8),
                         [replace(original, start=0, end=.8)])

    def test_encoded_video_preserves_onsets_and_silence_at_source_fps(self):
        """Exercise real PNG concat, overlay encoding, compositing and decoding."""
        intervals = [(.051, .151), (.211, .271)]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for fps in (24, 30, 60):
                with self.subTest(fps=fps):
                    source, output = root / f'in{fps}.mp4', root / f'out{fps}.mp4'
                    run_ffmpeg('-y', '-f', 'lavfi', '-i', f'color=c=black:s=320x180:r={fps}:d=0.5',
                               '-c:v', 'libx264', '-pix_fmt', 'yuv420p', str(source))
                    states = [SubtitleState([RenderedWord('VISIBLE', 30, 60)], start, end)
                              for start, end in intervals]
                    compose(source, output, states, VideoInfo(320, 180, fps, .5),
                            StyleConfig(font_path=str(FONT), font_size=32))
                    capture = cv2.VideoCapture(str(output))
                    try:
                        self.assertTrue(capture.isOpened())
                        self.assertAlmostEqual(capture.get(cv2.CAP_PROP_FPS), fps, places=3)
                        visible = []
                        while True:
                            ok, frame = capture.read()
                            if not ok:
                                break
                            visible.append(int(frame.max()) > 100)
                    finally:
                        capture.release()
                    self.assertEqual(len(visible), fps // 2)
                    self.assertEqual(visible, [any(start <= i / fps < end for start, end in intervals)
                                               for i in range(len(visible))])


if __name__ == '__main__':
    unittest.main()
