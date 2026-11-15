"""V3 typography, cumulative reveal, geometry and benchmark integration contracts."""
import io
import json
import math
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageDraw

from magic_hour_subtitles._3_creative.planning.caption_analysis import analyze_captions, WEAK_EMPHASIS_WORDS
from magic_hour_subtitles._5_render.compositor import compose
from magic_hour_subtitles._4_layout.layout import LayoutEngine, resolve_visual_config
from magic_hour_subtitles.core.models import (Caption, FontRole, LayoutConfig, PipelineConfig,
                                        Placement, PlacementPlan, StyleConfig, VideoInfo, Word)
from magic_hour_subtitles.pipeline import run_pipeline
from magic_hour_subtitles.pipeline_support import _validate_state_coverage
from magic_hour_subtitles._5_render.renderer import SubtitleRenderer
from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner
from magic_hour_subtitles._3_creative.style.renderer_style_defaults import DYNAMIC_STYLE_DEFAULTS, get_word_font_role
from magic_hour_subtitles._3_creative.typography.typography import (FONT_REGISTRY, FontPair, measure_text, measure_word,
                                            resolve_font_pair)
from scripts.benchmark.generate_reference_outputs import build_config, generate
from scripts.benchmark.evaluate_benchmarks import evaluate
from magic_hour_subtitles.core.contracts import CaptionStyleMode

ROOT = Path(__file__).resolve().parents[1]


def plan_for(text, duration=.3, start=0):
    return analyze_captions([Caption([Word(t, start+i*duration, start+(i+1)*duration)
                                     for i, t in enumerate(text.split())])])[0]


class StyleV3Tests(unittest.TestCase):
    def setUp(self):
        self.video = VideoInfo(1280, 720, 30, 10)
        self.style, self.layout = resolve_visual_config(
            self.video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), LayoutConfig(margin_x=128))
        self.engine = LayoutEngine(self.video, self.style, self.layout)

    def test_opt_in_and_generic_role_compatibility(self):
        self.assertFalse(StyleConfig().caption_style_mode is CaptionStyleMode.DYNAMIC)
        self.assertNotIn(self.style.caption_style_mode, (CaptionStyleMode.EDITORIAL, CaptionStyleMode.POLISHED))
        self.assertIs(FontRole.PRIMARY, FontRole.NORMAL)
        self.assertIs(FontRole.HIGHLIGHT, FontRole.EDITORIAL)
        for mode in (CaptionStyleMode.EDITORIAL, CaptionStyleMode.POLISHED):
            style, _ = resolve_visual_config(self.video, StyleConfig(caption_style_mode=mode), self.layout)
            self.assertFalse(style.caption_style_mode is CaptionStyleMode.DYNAMIC)
            self.assertEqual(style.primary_tracking_em, 0)

    def test_pair_fonts_license_and_deterministic_metadata(self):
        pair = resolve_font_pair(self.style.font_pair)
        self.assertEqual(pair.primary_font.key, 'montserrat_bold')
        self.assertEqual(pair.highlight_font.key, 'allura_regular')
        self.assertAlmostEqual(pair.primary_scale, 1.0)
        # highlight_scale = pair.highlight_scale(1.375) * optical_scale(1.20) = 1.65
        self.assertAlmostEqual(pair.highlight_scale, 1.65)
        for font in (pair.primary_font, pair.highlight_font):
            self.assertTrue(font.path.is_file())
            self.assertEqual(font.license, 'OFL-1.1')
            self.assertTrue(font.source.startswith('https://github.com/'))
        self.assertEqual(json.dumps(pair.to_metadata()), json.dumps(resolve_font_pair('veed_script').to_metadata()))
        self.assertIn('instrument_serif_italic', FONT_REGISTRY)
        self.assertIn('montserrat_extra_bold', FONT_REGISTRY)

    def test_missing_pair_font_file_and_invalid_shift_errors(self):
        with self.assertRaisesRegex(ValueError, 'Unknown font pair'):
            resolve_font_pair('missing')
        for role in ('primary', 'highlight'):
            with self.assertRaisesRegex(ValueError, f'unknown {role} font'):
                resolve_font_pair(FontPair('bad', 'Bad',
                    'missing' if role == 'primary' else 'roboto_bold',
                    'missing' if role == 'highlight' else 'allura_regular'))
        font = FONT_REGISTRY['allura_regular']
        with patch.dict(FONT_REGISTRY, allura_regular=replace(font, path=Path('missing.ttf'))):
            with self.assertRaisesRegex(FileNotFoundError, 'highlight font'):
                resolve_font_pair('veed_script')
        with patch.dict(FONT_REGISTRY, allura_regular=replace(font, baseline_shift_em=float('nan'))):
            with self.assertRaisesRegex(ValueError, 'baseline shift'):
                resolve_font_pair('veed_script')

    def test_primary_is_static_montserrat_weight_700_normal_width(self):
        import struct
        data = FONT_REGISTRY['montserrat_bold'].path.read_bytes()
        count = struct.unpack_from('>H', data, 4)[0]
        tables = {}
        for index in range(count):
            tag, _checksum, offset, length = struct.unpack_from('>4sIII', data, 12+16*index)
            tables[tag] = (offset, length)
        self.assertNotIn(b'fvar', tables)
        self.assertEqual(struct.unpack_from('>HH', data, tables[b'OS/2'][0]+4), (700, 5))
        self.assertEqual(self.engine.font.getname(), ('Montserrat', 'Bold'))

    def test_negative_tracking_advances_and_cache(self):
        path = self.style.font_path
        plain = measure_text(path, 60, 'amazing', 0)
        tracked = measure_text(path, 60, 'amazing', -.025)
        self.assertLess(tracked.width, plain.width)
        self.assertAlmostEqual(tracked.advance, plain.advance - 6 * 60 * .025, delta=1)
        self.assertIs(tracked, measure_text(path, 60, 'amazing', -.025))
        self.assertEqual(len(tracked.glyphs), 7)
        self.assertEqual(len(measure_text(path, 60, 'e\u0301', -.025).glyphs), 1)

    def test_tracking_measurement_matches_drawn_ink(self):
        for text in ('AVATAR', 'So', 'amazing', 'photographer', '14,000'):
            for tracking in (-.015, -.025, -.040):
                run = measure_text(self.style.font_path, 60, text, tracking)
                image = Image.new('RGBA', (1000, 200))
                run.draw(ImageDraw.Draw(image), (20, 100), (255, 255, 255, 255))
                box = image.getbbox()
                expected = (20+run.bbox[0], 100+run.bbox[1], 20+run.bbox[2], 100+run.bbox[3])
                # Pillow bbox includes small side bearings; all ink must fit it.
                self.assertGreaterEqual(box[0], math.floor(expected[0])-1)
                self.assertGreaterEqual(box[1], math.floor(expected[1])-1)
                self.assertLessEqual(box[2], math.ceil(expected[2])+1)
                self.assertLessEqual(box[3], math.ceil(expected[3])+1)
                self.assertLess(abs((box[2]-box[0])-(run.bbox[2]-run.bbox[0])), 8)

    def test_script_whole_run_and_optical_baseline(self):
        run = measure_word(self.style, 'amazing', FontRole.HIGHLIGHT, self.style.editorial_scale)
        self.assertEqual(run.glyphs, (('amazing', 0.0),))
        self.assertEqual(run.font.getname()[0], 'Allura')
        # baseline_shift_em is now -0.030 (updated from -0.025 to ground enlarged script word).
        self.assertAlmostEqual(run.baseline_shift, run.font.size * -.030)
        self.assertGreater(run.bbox[3], 0)  # room for script descenders
        body = measure_word(self.style, 'amazing', FontRole.PRIMARY, 1)
        self.assertGreater(run.width, body.width)
        # Enlarged Allura stays within 35% of font_size of the primary top edge.
        self.assertLess(abs(run.bbox[1]-body.bbox[1]), self.style.font_size*.35)

    def test_tracking_changes_wrapping_using_the_same_slot_measurements(self):
        plan = plan_for('we had this')
        plain = LayoutEngine(self.video, replace(self.style, primary_tracking_em=0), self.layout)
        tracked_width = self.engine.measure_dynamic_caption(plan)[0]
        plain_width = plain.measure_dynamic_caption(plan)[0]
        area = (tracked_width + plain_width) / 2
        layout = replace(self.layout, margin_x=round((self.video.width-area)/2))
        tracked = LayoutEngine(self.video, self.style, layout)
        plain = LayoutEngine(self.video, replace(self.style, primary_tracking_em=0), layout)
        self.assertEqual(tracked.dynamic_line_count(plan), 1)
        self.assertEqual(plain.dynamic_line_count(plan), 2)

    def test_one_highlight_and_no_forced_filler(self):
        for text in ('So we had this amazing', 'our amazing foundation', '14,000 enormous machines'):
            plan = plan_for(text)
            roles = [get_word_font_role(plan, i, self.style) for i in range(len(plan.caption.words))]
            self.assertEqual(roles.count(FontRole.HIGHLIGHT), 1)
        for text in ('it is just like that', *WEAK_EMPHASIS_WORDS):
            plan = plan_for(text)
            self.assertTrue(all(get_word_font_role(plan, i, self.style) is FontRole.PRIMARY
                                for i in range(len(plan.caption.words))))

    def test_cumulative_reveal_spoken_visible_future_hidden_stable_coordinates(self):
        plan = plan_for('Build robust systems today')
        states = self.engine.build_dynamic_states([plan])
        final = states[-1].rendered_words
        self.assertEqual(len(states[0].rendered_words), 1)
        self.assertEqual(len(final), 4)
        for state in states:
            active = max(i for i,w in enumerate(plan.caption.words) if w.start <= state.start+1e-8)
            self.assertEqual([w.text for w in state.rendered_words], [w.text for w in final[:active+1]])
            for i, word in enumerate(state.rendered_words):
                self.assertEqual((word.x, word.y), (final[i].x, final[i].y))
                if i < active:
                    self.assertEqual(word.opacity, 1)
                    self.assertEqual(word.scale, self.style.editorial_scale if word.font_role is FontRole.HIGHLIGHT else 1)
        self.assertEqual(states[0].rendered_words[0].x, final[0].x)

    def test_highlight_scale_increase_does_not_shift_prior_word_coordinates(self):
        """Regression: enlarging Allura highlight must not shift any already-revealed word.

        Builds two layout engines with different highlight_scale values and verifies
        that the (x, y) of every PRIMARY-role word in the final state is identical.
        The highlight word slot changes size, but because the layout precomputes the
        complete caption geometry before reveal starts, all previously-revealed primary
        tokens must remain at exactly the same position regardless of highlight scale.
        """
        plan = plan_for('So we had this amazing')

        # Old scale: 1.50 resolved (pair=1.25 × optical=1.20)
        old_style = replace(self.style, editorial_scale=1.50)
        engine_old = LayoutEngine(self.video, old_style, self.layout)

        # New scale: 1.65 resolved (pair=1.375 × optical=1.20) — the current engine.
        engine_new = self.engine

        final_old = engine_old.build_dynamic_states([plan])[-1].rendered_words
        final_new = engine_new.build_dynamic_states([plan])[-1].rendered_words

        self.assertEqual(len(final_old), len(final_new), "word count must be identical")
        for old_word, new_word in zip(final_old, final_new):
            self.assertEqual(old_word.text, new_word.text)
            if old_word.font_role is not FontRole.HIGHLIGHT:
                self.assertEqual(
                    (old_word.x, old_word.y), (new_word.x, new_word.y),
                    f"Primary word {old_word.text!r} coordinate shifted after highlight enlargement",
                )

    def test_completed_caption_holds_until_next_reveal_then_resets(self):
        first = plan_for('So we had this amazing')
        second = plan_for('foundation where no', start=2)
        states = self.engine.build_dynamic_states([first, second])
        next_state = next(s for s in states if s.start >= 2)
        self.assertEqual([w.text for w in next_state.rendered_words], ['foundation'])
        held = states[states.index(next_state) - 1]
        self.assertEqual([w.text for w in held.rendered_words], first.caption.text.split())
        self.assertLess(held.start, first.caption.end)
        self.assertEqual(held.end, next_state.start)
        self.assertGreaterEqual(next_state.start, second.caption.start)
        self.assertEqual(states[-1].end, self.video.duration)
        self.assertTrue(all(a.end == b.start for a, b in zip(states, states[1:])))
        self.assertTrue(all(w.opacity == 1 for w in held.rendered_words))

    def test_timing_positive_bounded_short_and_disabled(self):
        for duration in (.01, .04, .08, .12, .15, .3):
            plan = plan_for('build massive machine', duration)
            states = self.engine.build_dynamic_states([plan])
            for state in states:
                self.assertGreater(state.end, state.start)
                active = next(w for w in state.rendered_words if w.is_current)
                word = next(w for w in plan.caption.words if w.text == active.text)
                self.assertGreaterEqual(state.start, word.start)
                self.assertLessEqual(state.end, self.video.duration)
                self.assertTrue(all(w.start <= state.start for w in plan.caption.words
                                    if w.text in [r.text for r in state.rendered_words]))
            self.assertEqual(states[-1].end, self.video.duration)
            self.assertTrue(all(a.end == b.start for a, b in zip(states, states[1:])))
        engine = LayoutEngine(self.video, replace(self.style, enable_animation=False), self.layout)
        self.assertEqual(len(engine.build_dynamic_states([plan_for('build massive machine')])), 3)

    def test_zero_length_and_equal_timestamp_words_never_cross_boundaries(self):
        plan = analyze_captions([Caption([Word('So', 0, 0), Word('we', 0, .2), Word('amazing', .2, .2)])])[0]
        states = self.engine.build_dynamic_states([plan])
        self.assertTrue(all(s.end > s.start for s in states))
        self.assertTrue(all(a.end <= b.start for a, b in zip(states, states[1:])))
        self.assertTrue(all(s.end <= self.video.duration for s in states))
        self.assertEqual(states[-1].end, self.video.duration)
        _validate_state_coverage(plan.caption.words, states, progressive=True)

    def test_soft_reveal_has_gradual_opacity_and_keeps_spoken_words_settled(self):
        plan = plan_for('Build robust systems today', duration=.4, start=.5)
        states = self.engine.build_dynamic_states([plan])
        self.assertGreaterEqual(states[0].start, .5)
        for count in range(1, len(plan.caption.words) + 1):
            reveal = [s for s in states if len(s.rendered_words) == count]
            opacities = [s.rendered_words[-1].opacity for s in reveal]
            self.assertGreaterEqual(len(set(opacities)), 3)
            self.assertEqual(opacities, sorted(opacities))
            self.assertEqual(opacities[-1], 1)
            for state in reveal:
                self.assertTrue(all(w.opacity == 1 and w.scale == 1
                                    for w in state.rendered_words[:-1]))
        disabled = LayoutEngine(self.video, replace(self.style, enable_animation=False), self.layout)
        static_states = disabled.build_dynamic_states([plan])
        for count, static in enumerate(static_states, 1):
            animated = next(s for s in states if len(s.rendered_words) == count)
            self.assertEqual(animated.start, static.start)

    def test_larger_dynamic_keyword_scale_is_idempotent(self):
        pair = resolve_font_pair(self.style.font_pair)
        self.assertAlmostEqual(self.style.editorial_scale, pair.highlight_scale * 1.12)
        resolved, _ = resolve_visual_config(self.video, self.style, self.layout)
        self.assertEqual(resolved.editorial_scale, self.style.editorial_scale)

    def test_final_wrapping_portrait_bounds_and_no_reflow(self):
        for width, height in ((480,854), (720,1280), (1080,1920), (1280,720)):
            video = VideoInfo(width,height,30,3)
            style, layout = resolve_visual_config(video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), LayoutConfig(margin_x=round(width*.1)))
            engine = LayoutEngine(video,style,layout)
            plan = plan_for('So we had this amazing')
            box_width, box_height = engine.measure_dynamic_caption(plan)
            self.assertLessEqual(box_width, width-2*layout.margin_x)
            self.assertLess(box_height, height*.30)
            self.assertLessEqual(engine.dynamic_line_count(plan),2)
            states = engine.build_dynamic_states([plan])
            expected = [(w.x,w.y) for w in states[-1].rendered_words]
            for state in states:
                self.assertEqual([(w.x,w.y) for w in state.rendered_words], expected[:len(state.rendered_words)])

    def test_shadow_only_rgba_and_actual_placement_bounds(self):
        plan = plan_for('Build robust systems today')
        width,height = self.engine.measure_dynamic_caption(plan)
        placement = Placement('test', 150, 100, width, height)
        states = self.engine.build_dynamic_states([plan], [PlacementPlan(plan,placement)])
        renderer = SubtitleRenderer(self.video,self.style)
        self.assertEqual(self.style.outline_width,0)
        self.assertEqual(self.style.font_color,self.style.highlight_color)
        for state in states:
            image = renderer.render(state)
            self.assertEqual(image.mode,'RGBA')
            x0,y0,x1,y1 = image.getbbox()
            self.assertGreaterEqual(x0,placement.x-1)
            self.assertGreaterEqual(y0,placement.y-1)
            self.assertLessEqual(x1,placement.x+width+1)
            self.assertLessEqual(y1,placement.y+height+1)
        plain = SubtitleRenderer(self.video,replace(self.style,shadow_alpha=0)).render(states[-1])
        shadowed = renderer.render(states[-1])
        self.assertNotEqual(plain.tobytes(),shadowed.tobytes())
        # ``get_flattened_data`` is only available in newer Pillow releases;
        # ``getdata`` supports the full Python/Pillow range in the CI matrix.
        self.assertTrue(any(r==g==b==0 and 0<a<255 for r,g,b,a in shadowed.getdata()))

    def test_portrait_phrase_does_not_pay_for_safe_margins_twice(self):
        video=VideoInfo(480,854,30,3)
        style,layout=resolve_visual_config(video,StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC),LayoutConfig(margin_x=48))
        engine=LayoutEngine(video,style,layout)
        plan=plan_for('so much energy and money')
        self.assertEqual(engine.dynamic_line_count(plan),2)
        self.assertLessEqual(engine.measure_dynamic_caption(plan)[0],video.width-2*layout.margin_x)

    def test_responsive_shadow(self):
        styles = [resolve_visual_config(VideoInfo(h*16//9,h,30,2),StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC),LayoutConfig())[0]
                  for h in (360,720,1080)]
        self.assertEqual([s.outline_width for s in styles],[0,0,0])
        self.assertEqual([s.shadow_alpha for s in styles],[155,155,155])
        self.assertLess(styles[0].shadow_blur,styles[1].shadow_blur)
        self.assertLess(styles[1].shadow_blur,styles[2].shadow_blur)

    def test_pipeline_smart_placement_gets_complete_bounds_no_segmentation(self):
        words = plan_for('So we had this amazing').caption.words
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)/'in.mp4'; source.write_bytes(b'video')
            config = PipelineConfig(source,Path(directory)/'out.mp4',StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC),self.layout,
                                    smart_placement=True,behind_subject=True)
            with patch('magic_hour_subtitles.pipeline.extract_audio') as extract, \
                 patch('magic_hour_subtitles.pipeline.transcribe',return_value=words) as transcription, \
                 patch('magic_hour_subtitles.pipeline.align_words', return_value=words), \
                 patch('magic_hour_subtitles.pipeline.VisionAnalyzer') as vision, \
                 patch('magic_hour_subtitles.pipeline.PlacementPlanner') as planner, \
                 patch('magic_hour_subtitles.pipeline.OcclusionPlanner') as occlusion, \
                 patch('magic_hour_subtitles.pipeline.compose') as compositor:
                vision.return_value.analyze.return_value=[]
                planner.return_value.plan.return_value=[]
                run_pipeline(config,video_info=self.video)
                extract.assert_not_called()
                self.assertEqual(transcription.call_args.args[0], source)
                self.assertTrue(transcription.call_args.kwargs['speech_timing'])
                vision.return_value.analyze.assert_called_once()
                self.assertEqual(planner.call_args.kwargs['person_safe_threshold'], .12)
                call=planner.return_value.plan.call_args
                opening_plan = call.args[0][0]
                self.assertEqual(opening_plan.dynamic_hero_index, 4)
                self.assertEqual(call.args[2], [self.engine.measure_dynamic_caption(opening_plan)])
                occlusion.assert_not_called()
                self.assertFalse(compositor.call_args.kwargs.get('behind_subject',False))
                self.assertTrue(compositor.call_args.kwargs['style'].caption_style_mode is CaptionStyleMode.DYNAMIC)
                self.assertTrue(config.behind_subject)
                self.assertEqual(config.style, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC))

    def test_dynamic_overlap_limit_rejects_new_collision_without_changing_legacy(self):
        metrics = {'head':0., 'person':.2041, 'object_foreground':0., 'clutter':.1, 'motion':.1}
        self.assertTrue(PlacementPlanner._anchor_safety(metrics)[0])
        self.assertFalse(PlacementPlanner._anchor_safety(metrics,.12)[0])
        candidates={'near-subject':metrics, 'clear':dict(metrics,person=.01)}
        planner=PlacementPlanner(self.video,self.layout,person_safe_threshold=.12)
        self.assertEqual(planner._safe_choice(candidates,{'near-subject':.95,'clear':.90}),'clear')

    def test_direct_compositor_forces_conventional_overlay(self):
        with tempfile.TemporaryDirectory() as directory:
            states=self.engine.build_dynamic_states([plan_for('amazing')])
            with patch('magic_hour_subtitles._5_render.compositor.run_ffmpeg'), \
                 patch('magic_hour_subtitles._5_render.compositor._compose_final') as final, \
                 patch('magic_hour_subtitles._5_render.compositor.validate_exported_video') as validate:
                final.side_effect = lambda _source, _overlay, output, *_args, **_kwargs: output.write_bytes(b'video')
                compose(Path(directory)/'in.mp4',Path(directory)/'out.mp4',states,
                        self.video,self.style,behind_subject=True)
                self.assertFalse(final.call_args.kwargs['behind_subject'])
                validate.assert_called_once()


class V3BenchmarkTests(unittest.TestCase):
    def test_generation_and_evaluation_paths_and_cli(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);bench=root/'benchmarks';(bench/'inputs').mkdir(parents=True)
            (bench/'inputs/one.mp4').write_bytes(b'video')
            manifest=bench/'benchmark_manifest.json'
            manifest.write_text(json.dumps({'videos':[{'id':'one','input':'benchmarks/inputs/one.mp4','category':'talking_head'}]}))
            output=io.StringIO()
            with redirect_stdout(output):
                self.assertEqual(generate(manifest,{'one'},dry_run=True,caption_style_mode=CaptionStyleMode.DYNAMIC),0)
            self.assertIn('dynamic_outputs',output.getvalue())
            self.assertIn('one_dynamic.json',output.getvalue())
            (bench/'metadata').mkdir()
            (bench/'metadata/one_dynamic.json').write_text(json.dumps({'width':1280,'height':720,'words':[],'captions':[]}))
            for folder in ('dynamic_outputs','veed_outputs'):
                (bench/folder).mkdir(exist_ok=True);(bench/folder/'one.mp4').write_bytes(b'video')
            with patch('scripts.benchmark.evaluate_benchmarks.create_comparison_video') as comparison, \
                 patch('scripts.benchmark.evaluate_benchmarks.commit_staged_media') as commit, redirect_stdout(io.StringIO()):
                self.assertEqual(evaluate(manifest,caption_style_mode=CaptionStyleMode.DYNAMIC,comparison_videos=True),0)
                self.assertEqual(comparison.call_args.kwargs['left_label'],'MAGIC HOUR DYNAMIC')
                self.assertEqual(commit.call_args.args[1].name,'one_dynamic_comparison.mp4')
            for script in ('generate_reference_outputs.py','evaluate_benchmarks.py'):
                args=['--style-mode','dynamic','--manifest',str(manifest)]
                if script=='generate_reference_outputs.py':args+=['--dry-run']
                result=subprocess.run([sys.executable,str(ROOT/'scripts'/'benchmark'/script),*args],capture_output=True,text=True)
                self.assertEqual(result.returncode,0,result.stderr)
                result=subprocess.run([sys.executable,str(ROOT/'scripts'/'benchmark'/script),'--style-mode','v3'],capture_output=True,text=True)
                self.assertEqual(result.returncode,2)

    def test_benchmark_flags_and_sizing(self):
        with patch('scripts.benchmark.generate_reference_outputs.get_video_info',return_value=VideoInfo(1280,720,30,2)):
            config,video=build_config(Path('in.mp4'),Path('out.mp4'),caption_style_mode=CaptionStyleMode.DYNAMIC)
        style,_=resolve_visual_config(video,config.style,config.layout)
        self.assertEqual(style.font_size,43)
        self.assertTrue(config.smart_placement)
        self.assertFalse(config.behind_subject)
        self.assertEqual(config.whisper_model,'large-v3-turbo')


if __name__ == '__main__':
    unittest.main()
