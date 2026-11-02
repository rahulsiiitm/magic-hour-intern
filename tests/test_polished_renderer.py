"""V2 visual invariants and isolation from frozen V1/legacy behavior."""
import hashlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from magic_hour_subtitles._3_creative.planning.caption_analysis import analyze_captions, WEAK_EMPHASIS_WORDS
from magic_hour_subtitles._2_speech.caption_chunker import chunk_words, refine_phrase_boundaries
from magic_hour_subtitles._5_render.compositor import compose
from magic_hour_subtitles._4_layout.layout import LayoutEngine, resolve_visual_config
from magic_hour_subtitles.core.models import Caption, FontRole, LayoutConfig, PipelineConfig, StyleConfig, VideoInfo, Word
from magic_hour_subtitles.pipeline import run_pipeline
from magic_hour_subtitles._5_render.renderer import SubtitleRenderer
from magic_hour_subtitles._3_creative.style.renderer_style_defaults import EDITORIAL_STYLE_DEFAULTS, POLISHED_STYLE_DEFAULTS, get_word_font_role
from scripts.benchmark.generate_reference_outputs import build_config, generate
from scripts.benchmark.evaluate_benchmarks import evaluate
from magic_hour_subtitles.core.contracts import CaptionStyleMode


ROOT = Path(__file__).resolve().parents[1]


def plans_for(text):
    return analyze_captions([Caption([Word(t, i * .25, (i + 1) * .25)
                                     for i, t in enumerate(text.split())])])


class StyleV2Tests(unittest.TestCase):
    def setUp(self):
        self.video = VideoInfo(1080, 1920, 30, 10)
        self.style, self.layout = resolve_visual_config(
            self.video, StyleConfig(caption_style_mode=CaptionStyleMode.POLISHED), LayoutConfig())
        self.engine = LayoutEngine(self.video, self.style, self.layout)

    def test_opt_in_and_classic_pixel_snapshot(self):
        self.assertFalse(StyleConfig().caption_style_mode is CaptionStyleMode.POLISHED)
        self.assertFalse(self.style.caption_style_mode is CaptionStyleMode.EDITORIAL)
        self.assertEqual(EDITORIAL_STYLE_DEFAULTS.editorial_scale, 1.14)
        self.assertEqual(EDITORIAL_STYLE_DEFAULTS.active_scale_delta, .05)
        video = VideoInfo(640, 360, 30, 2)
        style, layout = resolve_visual_config(video, StyleConfig(caption_style_mode=CaptionStyleMode.EDITORIAL), LayoutConfig(margin_x=64))
        plans = analyze_captions([Caption([Word('This', 0, .2), Word('massive', .2, .6), Word('machine', .6, 1)])])
        states = LayoutEngine(video, style, layout).build_dynamic_states(plans)
        rendered = [SubtitleRenderer(video, style).render(state) for state in states]
        if sys.platform.startswith('linux'):
            # Pillow's bundled FreeType rasterizer produces different bytes on
            # Linux. Keep portable render invariants here; exact state hashes
            # and Windows/macOS pixel snapshots cover regression behavior.
            self.assertTrue(all(image.mode == 'RGBA' and image.getbbox() for image in rendered))
        else:
            digest = hashlib.sha256(b''.join(image.tobytes() for image in rendered)).hexdigest()
            self.assertEqual(digest, '7ca9df7c5e2f4bf8341b6dd7845a67e3d94966de56bff415101c3ea1f83d0d98')

    def test_hero_is_optional_and_function_words_rejected(self):
        for text in ["I'd say sort of more", "it is just like that", "literally actually something", "could you do that?"]:
            plan = plans_for(text)[0]
            self.assertIsNone(plan.confident_emphasis_index, text)
            self.assertFalse(any(get_word_font_role(plan, i, self.style) is FontRole.EDITORIAL
                                 for i in range(len(plan.caption.words))))
        for text in sorted(WEAK_EMPHASIS_WORDS):
            self.assertIsNone(plans_for(text)[0].confident_emphasis_index, text)

    def test_strong_semantics_and_max_one_hero(self):
        for text, expected in [("It weighs 14,000 tons", "14,000"),
                               ("our amazing foundation", "amazing"),
                               ("but expensive machinery", "expensive"),
                               ("she was a photographer", "photographer")]:
            plan = plans_for(text)[0]
            roles = [get_word_font_role(plan, i, self.style) for i in range(len(plan.caption.words))]
            self.assertEqual(roles.count(FontRole.EDITORIAL), 1)
            self.assertEqual(plan.caption.words[plan.confident_emphasis_index].text, expected)

    def test_hero_matches_during_local_fitting_and_transcript_analysis(self):
        caption = plans_for('extraordinary machines')[0].caption
        local = analyze_captions([caption])[0].confident_emphasis_index
        transcript = analyze_captions([caption, *[plans_for('extraordinary')[0].caption for _ in range(10)]])
        self.assertEqual(transcript[0].confident_emphasis_index, local)

    def test_states_fixed_neighbors_baseline_and_rgba(self):
        plans = plans_for('a massive wheel')
        states = self.engine.build_dynamic_states(plans)
        coordinates = [(w.x, w.y) for w in states[0].rendered_words]
        renderer = SubtitleRenderer(self.video, self.style)
        for state in states:
            self.assertEqual([(w.x, w.y) for w in state.rendered_words], coordinates)
            self.assertEqual(len({w.y for w in state.rendered_words}), 1)
            for w in state.rendered_words:
                if not w.is_current:
                    self.assertEqual(w.opacity, 1)
                    self.assertEqual(w.scale, self.style.editorial_scale if w.font_role is FontRole.EDITORIAL else 1)
            image = renderer.render(state)
            self.assertEqual(image.mode, 'RGBA')
            self.assertEqual(image.size, (1080, 1920))
            box = image.getbbox()
            self.assertIsNotNone(box)
            self.assertGreaterEqual(box[0], self.layout.margin_x - 5)
            self.assertLessEqual(box[2], self.video.width - self.layout.margin_x + 5)
        self.assertIn(FontRole.EDITORIAL, [w.font_role for w in states[0].rendered_words])

    def test_animation_durations_boundaries_and_monotonic_onset(self):
        words = [Word('short', 0, .05), Word('medium', .05, .18), Word('massive', .18, .60)]
        states = self.engine.build_dynamic_states(analyze_captions([Caption(words)]))
        for index, word in enumerate(words):
            selected = [s for s in states if s.rendered_words[index].is_current]
            self.assertEqual(len(selected), [1, 2, 3][index])
            self.assertEqual(selected[0].start, word.start)
            self.assertEqual(selected[-1].end, word.end)
            scales = [s.rendered_words[index].scale for s in selected]
            self.assertEqual(scales, sorted(scales))
            for s in selected:
                self.assertGreater(s.end, s.start)
                self.assertLessEqual(s.end, word.end)
        no_animation = LayoutEngine(self.video, replace(self.style, enable_animation=False), self.layout)
        self.assertEqual(len(no_animation.build_dynamic_states(analyze_captions([Caption(words)]))), 3)

    def test_overlapping_and_zero_duration_words_never_cross_boundaries(self):
        words = [Word('zero', 0, 0), Word('same', 0, .2), Word('overlap', .1, .4)]
        states = self.engine.build_dynamic_states(analyze_captions([Caption(words)]))
        for s in states:
            self.assertGreater(s.end, s.start)
            active = next(i for i, w in enumerate(s.rendered_words) if w.is_current)
            if active + 1 < len(words):
                self.assertLessEqual(s.end, words[active + 1].start)

    def test_portrait_responsive_stroke_shadow_and_compact_slots(self):
        smaller, _ = resolve_visual_config(VideoInfo(360, 640, 30, 2), StyleConfig(caption_style_mode=CaptionStyleMode.POLISHED), LayoutConfig())
        self.assertLessEqual(self.style.font_size, round(1920 * .039))
        self.assertEqual(self.layout.max_lines, 2)
        self.assertLess(smaller.outline_width, self.style.outline_width)
        self.assertLess(smaller.shadow_blur, self.style.shadow_blur)
        self.assertEqual(self.style.shadow_alpha, 115)
        plan = plans_for('massive machinery')[0]
        index = plan.confident_emphasis_index
        width = self.engine._dynamic_slot_width(plan.caption.words[index].text, plan, index)
        font = self.engine._dynamic_font(1.145, FontRole.EDITORIAL)
        box = font.getbbox(plan.caption.words[index].text, anchor='ls')
        self.assertAlmostEqual(width, max(font.getlength(plan.caption.words[index].text), box[2] - box[0]))

    def test_balanced_wrap_and_phrase_coverage(self):
        plan = plans_for('This machine needs more energy')[0]
        lines, *_ = self.engine._dynamic_caption_geometry(plan)
        self.assertLessEqual(len(lines), 2)
        self.assertTrue(all(len(line) > 1 for line in lines))
        words = [Word(t, i*.25, (i+1)*.25) for i,t in enumerate('The machine is much bigger than most buildings in this town'.split())]
        captions = chunk_words(words, portrait=True)
        refined = refine_phrase_boundaries(captions, portrait=True)
        self.assertEqual([id(w) for c in refined for w in c.words], [id(w) for w in words])
        self.assertFalse(any(c.words[-1].text == 'than' for c in refined[:-1]))

    def test_compact_grouping_is_opt_in_and_preserves_timestamps(self):
        words = [Word(t, i*.3, (i+1)*.3) for i,t in enumerate(
            'big machines need enormous amounts daily workers watch engines operate'.split())]
        legacy = chunk_words(words)
        polished = chunk_words(words, phrase_polish=True)
        self.assertEqual(len(legacy[0].words), 6)
        self.assertEqual(len(polished[0].words), 4)
        self.assertEqual([w for c in polished for w in c.words], words)

    def test_grouping_never_splits_joined_numeric_tokens(self):
        for prefix in ('It weighs over', 'This engine weighs well over'):
            words = [Word(t, i*.25, (i+1)*.25) for i,t in enumerate(
                (prefix + ' 14 ,000 tons and is bigger than buildings.').split())]
            captions = refine_phrase_boundaries(chunk_words(words, phrase_polish=True), portrait=True)
            self.assertTrue(any('14,000' in c.text for c in captions))
            self.assertFalse(any(c.text.startswith(',000') or c.text.endswith('14') for c in captions))
            self.assertEqual([id(w) for c in captions for w in c.words], [id(w) for w in words])

    def test_polished_pipeline_keeps_placement_disables_occlusion_without_mutation(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)/'in.mp4'
            source.write_bytes(b'video')
            config = PipelineConfig(source, Path(directory)/'out.mp4', StyleConfig(caption_style_mode=CaptionStyleMode.POLISHED), LayoutConfig(),
                                    ai_creative=False, smart_placement=True, behind_subject=True)
            with patch('magic_hour_subtitles.pipeline.extract_audio'), \
                 patch('magic_hour_subtitles.pipeline.transcribe', return_value=plans_for('massive machine')[0].caption.words), \
                 patch('magic_hour_subtitles.pipeline.VisionAnalyzer') as vision, \
                 patch('magic_hour_subtitles.pipeline.PlacementPlanner') as planner, \
                 patch('magic_hour_subtitles.pipeline.OcclusionPlanner') as occlusion, \
                 patch('magic_hour_subtitles.pipeline.compose') as compose:
                vision.return_value.analyze.return_value = []
                planner.return_value.plan.return_value = []
                run_pipeline(config, video_info=self.video)
                vision.return_value.analyze.assert_called_once()
                planner.return_value.plan.assert_called_once()
                occlusion.assert_not_called()
                self.assertFalse(compose.call_args.kwargs.get('behind_subject', False))
                self.assertTrue(compose.call_args.kwargs['style'].caption_style_mode is CaptionStyleMode.POLISHED)
                self.assertTrue(config.behind_subject)
                self.assertEqual(config.style, StyleConfig(caption_style_mode=CaptionStyleMode.POLISHED))

    def test_direct_compositor_cannot_enable_polished_foreground(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video = VideoInfo(320, 240, 25, 1)
            style, layout = resolve_visual_config(video, StyleConfig(caption_style_mode=CaptionStyleMode.POLISHED), LayoutConfig())
            states = LayoutEngine(video, style, layout).build_dynamic_states(plans_for('massive'))
            with patch('magic_hour_subtitles._5_render.compositor.run_ffmpeg'), \
                 patch('magic_hour_subtitles._5_render.compositor.validate_exported_video') as validate, \
                 patch('magic_hour_subtitles._5_render.compositor._compose_final') as final:
                final.side_effect = lambda _source, _overlay, output, *_args, **_kwargs: output.write_bytes(b'video')
                compose(root/'input.mp4', root/'output.mp4', states, video, style, behind_subject=True)
                validate.assert_called_once()
                self.assertFalse(final.call_args.kwargs['behind_subject'])


class PolishedBenchmarkTests(unittest.TestCase):
    def test_build_config_polished_only_disables_compositing(self):
        with patch('scripts.benchmark.generate_reference_outputs.get_video_info', return_value=VideoInfo(1080, 1920, 30, 2)):
            for mode in (CaptionStyleMode.CLASSIC, CaptionStyleMode.EDITORIAL, CaptionStyleMode.POLISHED):
                config, _ = build_config(Path('in.mp4'), Path('out.mp4'), caption_style_mode=mode)
                self.assertTrue(config.smart_placement)
                self.assertEqual(config.behind_subject, mode is not CaptionStyleMode.POLISHED)
                self.assertEqual(config.whisper_model, 'large-v3-turbo')

    def test_generation_and_evaluation_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bench = root/'benchmarks'
            (bench/'inputs').mkdir(parents=True)
            (bench/'inputs'/'one.mp4').write_bytes(b'video')
            manifest = bench/'benchmark_manifest.json'
            manifest.write_text(json.dumps({'videos':[{'id':'one','input':'benchmarks/inputs/one.mp4','category':'talking_head'}]}))
            output = io.StringIO()
            with redirect_stdout(output):
                self.assertEqual(generate(manifest, {'one'}, dry_run=True, caption_style_mode=CaptionStyleMode.POLISHED), 0)
            self.assertIn('polished_outputs', output.getvalue())
            self.assertIn('one_polished.json', output.getvalue())
            (bench/'metadata').mkdir()
            (bench/'metadata'/'one_polished.json').write_text(json.dumps({'width':1080,'height':1920,'words':[],'captions':[]}))
            for folder in ('polished_outputs','veed_outputs'):
                (bench/folder).mkdir(exist_ok=True)
                (bench/folder/'one.mp4').write_bytes(b'video')
            with patch('scripts.benchmark.evaluate_benchmarks.create_comparison_video') as comparison, \
                 patch('scripts.benchmark.evaluate_benchmarks.commit_staged_media') as commit, redirect_stdout(io.StringIO()):
                self.assertEqual(evaluate(manifest, caption_style_mode=CaptionStyleMode.POLISHED, comparison_videos=True), 0)
                self.assertEqual(comparison.call_args.kwargs['left_label'], 'MAGIC HOUR POLISHED')
                self.assertEqual(commit.call_args.args[1].name, 'one_polished_comparison.mp4')
            self.assertTrue((bench/'reports'/'one_polished.md').is_file())
            self.assertFalse((bench/'reports'/'one_editorial.md').exists())

    def test_real_cli_accepts_polished_and_rejects_unknown_modes(self):
        result = subprocess.run([sys.executable, str(ROOT/'scripts/benchmark/generate_reference_outputs.py'), '--style-mode', 'polished',
                                 '--video-id', 'asus_product_tech', '--dry-run'], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        for script in ('generate_baselines.py','evaluate_benchmarks.py'):
            result = subprocess.run([sys.executable, str(ROOT/'scripts'/script), '--style-mode', 'v2'], capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)


if __name__ == '__main__':
    unittest.main()
